# An Introduction To Terahertz Time Domain Spectroscopy

In this document, we explore the setup and physical principles behind Terahertz time-domain spectroscopy. We then discuss the methods outlined in the 1996 paper *A Reliable Method for Extraction of Material Parameters in Terahertz Time-Domain Spectroscopy* where Duvillaret, Garet and Coutaz proposed a Newton-Raphson like algorithm to find the refractive index (n) and optical extinction coefficient ($\kappa$) and implement it in Python.

Link to pdf: [An_Intro_To_THz-TDS.pdf](An_Intro_To_THz-TDS.pdf)

The file `n_and_k_extractor.py` is the final script used to extract and plot the optical constants ($n$ and $\kappa$). It is preconfigured to run on the artificially generated dataset consisting of `synthetic_sam.csv` (sample pulse) and `synthetic_ref.csv` (reference pulse). To use it with other datasets, simply update the input filenames, sample thickness (`L`), and the high-SNR frequency region of interest.

## Acknowledgements
I am grateful to **Prof. Shriganesh Prabhu** and his research group (TIFR Mumbai) for their informal mentorship, guidance on the fundamentals of THz-TDS, providing real experimental data, and feedback throughout this reading and coding project.
