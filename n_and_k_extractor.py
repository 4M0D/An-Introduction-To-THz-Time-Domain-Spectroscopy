 
import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
#fig, axs = plt.subplots(5, 1, figsize=(12,10))


t_ref, E_ref = np.loadtxt("synthetic_ref.csv",delimiter=',', unpack=True)
t_sam, E_sam = np.loadtxt("synthetic_sam.csv",delimiter=',', unpack=True)
L=0.001 #thickness of sample in meters, here 1 mm 

##axs[0].plot(t_ref, E_ref, label="Reference")
##axs[0].plot(t_sam, E_sam, label="Sample")
##axs[0].set_title("Time Domain")
##axs[0].legend()

dt = t_ref[1] - t_ref[0]
Eref_fft = sp.fft.fft(E_ref)
Esam_fft = sp.fft.fft(E_sam)
freq = sp.fft.fftfreq(len(t_ref), d=dt)
##nonneg=(1.5>freq) & (freq>0)
##axs[1].plot(freq[nonneg], abs(Eref_fft)[nonneg], label="Reference")
##axs[1].plot(freq[nonneg], abs(Esam_fft)[nonneg], label="Sample")
##axs[1].set_title("Absolute Amplitudes in Frequency Domain")
##axs[1].legend()
guessf=0.2 #initial freq (THz) on which we find a guess in Method II
positive= (freq >guessf) & (freq < 1.7) #high SNR region

#============================================
#Guess method I: Analytical guess using n>>k.
#============================================
##analyzefreq= freq[positive]
##analyzeEref=Eref_fft[positive]
##analyzeEsam=Esam_fft[positive]
##
##H=analyzeEsam/analyzeEref #Transmission coefficient 
##rho = np.abs(H)
##phi_raw = -np.unwrap(np.angle(H))
##
##a, b = np.polyfit(analyzefreq, phi_raw, 1)   
##phi_true = phi_raw - b # we linear fitted phi wrt frequency and subtract to ensure phi=0 for frequency=0
##n_guess=1+phi_true*c/(2*np.pi*analyzefreq*L) 
##k_guess=(c/(2*np.pi*analyzefreq*L))*np.log(4*n_guess/(rho*(n_guess+1)**2))

c=299792458 *10**(-12) # in meters per picosecond
Eref_fft=Eref_fft[positive]
Esam_fft = Esam_fft[positive]
T_meas=Esam_fft/Eref_fft
freq=freq[positive]
rho = np.abs(T_meas)
phi = -np.unwrap(np.angle(T_meas))
m, c_0 = np.polyfit(freq, phi, 1)   
phi = phi - c_0

def T_theory(n, k, f): 
    return ((4 * (n - 1j * k)) / (1 + n - 1j * k)**2) * np.exp(-1j * (n - 1 - 1j * k) * 2 * np.pi * f * L / c)
#from this we get the phase (to avoid the need for unwrapping arg(T_theory):
def phi_theory(n, k, f):
    term1 = (n - 1) * 2 * np.pi * f * L / c
    term2 = np.arctan2(k, n) - 2 * np.arctan2(k, 1 + n)
    return term1 + term2

def delta(n, k, f, rho,phi):
    T_th = T_theory(n, k, f)
    d1 = np.log(abs(T_th))-np.log(rho)
    d2 = phi_theory(n,k,f)- phi
    return (d1)**2 + (d2)**2 

def graddelta(n, k, f, rho,phi):
    h_n = 0.00001 + n/10000
    h_k = 0.00001 + k/10000
    dn = (delta(n+h_n, k, f, rho,phi) - delta(n-h_n, k, f, rho,phi)) / (2 * h_n)
    dk = (delta(n, k+h_k, f, rho,phi) - delta(n, k-h_k, f, rho,phi)) / (2 * h_k)
    return np.array([dn, dk])

def invhessian(n, k, f, rho,phi):
    h_n =  0.00001 + n/10000 
    h_k = 0.00001 + k/10000
    dnn = (delta(n+h_n, k, f, rho,phi) + delta(n-h_n, k, f, rho,phi) - 2 * delta(n, k, f,rho,phi)) / (h_n**2)
    dkk = (delta(n, k+h_k, f, rho,phi) + delta(n, k-h_k, f, rho,phi) - 2 * delta(n, k, f, rho,phi)) / (h_k**2)
    dnk = (delta(n+h_n, k+h_k, f, rho,phi) + delta(n-h_n, k-h_k, f, rho,phi) - delta(n-h_n, k+h_k, f, rho,phi) - delta(n+h_n, k-h_k, f, rho,phi)) / (4 * h_k * h_n)
    hess = [[dnn, dnk], [dnk, dkk]]
    return np.linalg.inv(hess)

#=============================================================
#Guess method II: Global grid of (n,k) that minimizes error.
#=============================================================
current_idx = np.argmin(np.abs(freq - guessf))
import itertools as itertools
resolution=0.1
ngrid=np.arange(1,3,resolution)
kgrid=np.arange(resolution,1,resolution)
nkgrid=itertools.product(ngrid, kgrid)
ideal_nk=[1.5,0]
errorvalue=delta(*ideal_nk,guessf,rho[current_idx],phi[current_idx])
for pair in nkgrid:
    test_nk=pair
    if delta(*test_nk,guessf,rho[current_idx],phi[current_idx])<errorvalue:
        ideal_nk=test_nk
        errorvalue=delta(*test_nk,guessf,rho[current_idx],phi[current_idx])
    else:
        continue
[n_current,k_current]=ideal_nk
#=============================================================
times=6 
n=np.zeros(len(freq))
k=np.zeros(len(freq))
for q in range(current_idx,len(freq)):
    T_m=(rho[q],phi[q])
    f=freq[q]
    for j in range(0,times):
        invhess=invhessian(n_current,k_current,f,*T_m)
        gradset=graddelta(n_current,k_current,f,*T_m)
        step=-invhess@gradset
        n_current=n_current + step[0]
        k_current=k_current + step[1]
    n[q]=n_current
    k[q]=k_current
r=(n,k)
##axs[2].plot(freq, r[0], label="n")
##axs[2].set_title("Complex Refractive Index = n-ik")
##axs[2].legend()   
##axs[2].set_xlabel("Frequency (THz)")
##
##
##axs[3].plot(freq, r[1], label="k")
##axs[3].legend()
##axs[3].set_xlabel("Frequency (THz)")
##
##
##axs[4].plot(freq, delta(*r,freq,T_meas))
##axs[4].set_title("Error function delta wrt frequency")
##axs[4].set_xlabel("Frequency (THz)")


# SciPy Low-Pass Butterworth Filter:
from scipy.signal import butter, filtfilt
cutoff_frequency = 0.6 #0 means keep 0 percent of the frequencies from above and 1 means keep all frequencies so no filtering. 0.6 keeps basic trend without oversmoothing to a constant or undersmoothing which would preserve ripples.
b, a = butter(N=2, Wn=cutoff_frequency, btype='low') #using 2nd order butterworth filter, higher order = sharper cutoff of higher frequencies in frequency domain

n_avg = filtfilt(b, a, r[0])
k_avg = filtfilt(b, a, r[1])
    
# ===================== Plotting =====================
import matplotlib as mpl
from matplotlib.ticker import AutoMinorLocator


mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 16,

    "axes.linewidth": 1.4,
    "axes.labelsize": 20,

    "xtick.labelsize": 15,
    "ytick.labelsize": 15,

    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,

    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,

    "legend.fontsize": 15,
})

# Golden-ratio figure size
width = 6.2                     # inches
height = width / 1.61803398875

# ---------- Refractive index ----------
fig, ax = plt.subplots(figsize=(width, height))

ax.plot(freq, n_avg,
        color="#0066CC",
        lw=2.0,
        solid_capstyle="round")


ax.set_xlabel("Frequency (THz)")
ax.set_ylabel("Refractive Index")

ax.set_xlim(freq.min(), freq.max())

ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.yaxis.set_minor_locator(AutoMinorLocator())

ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.7)
ax.grid(True, which='minor', linestyle='--', linewidth=0.35, alpha=0.5)
plt.tight_layout()
plt.savefig("n.pdf", dpi=600, bbox_inches="tight")
plt.savefig("n.png", dpi=600, bbox_inches="tight")

# ---------- Extinction coefficient ----------
fig, ax = plt.subplots(figsize=(width, height))

ax.plot(freq, k_avg,
        color="#D62728",
        lw=2.0,
        solid_capstyle="round")
ax.set_xlabel("Frequency (THz)")
ax.set_ylabel("Extinction Coefficient")

ax.set_xlim(freq.min(), freq.max())

ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.yaxis.set_minor_locator(AutoMinorLocator())

ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.7)
ax.grid(True, which='minor', linestyle='--', linewidth=0.35, alpha=0.5)
plt.tight_layout()
plt.savefig("k.pdf", dpi=600, bbox_inches="tight")
plt.savefig("k.png", dpi=600, bbox_inches="tight")



plt.figure()
plt.plot(freq, phi, "o", label="Data",color="cornflowerblue")
plt.plot(freq, m * freq, label="Linear Fit",color="red")
plt.xlabel("Frequency (THz)")
plt.ylabel("Phase")
plt.legend()


plt.figure()
plt.plot(freq, np.log(np.abs(T_meas)),
         color="red", label="log(|T_meas|)")
plt.xlabel("Frequency (THz)")
plt.ylabel("log(|T_meas|)")

plt.figure()
plt.plot(freq, delta(n,k,freq,rho,phi), "o",color="cornflowerblue", label="Error Function")
plt.xlabel("Frequency (THz)")
plt.ylabel("Error")
plt.legend()


plt.figure()
plt.plot(t_sam, E_sam, "-",color="red", label="Sample")
plt.plot(t_sam, E_ref, "-",color="blue", label="Reference")
plt.xlabel("Time (ps)")
plt.legend()



plt.tight_layout()
plt.show()
