# Notice

## Dataset

This project trains on the **SMS Spam Collection v.1** (UCI Machine Learning Repository, id 228).

- Almeida, T. & Gómez Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- Licensed under **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).
- The data is downloaded at run time into `data/raw/` and is **not** redistributed in this repository.

## Provenance / inspiration

The design was informed by an analysis of two public repositories that use the same corpus.
Neither carries a license, so **no code, notebooks, images or model files were copied**; only
high-level ideas (and their published pitfalls) were used and everything was re-implemented from scratch.
Their names and authors were not recorded when the project started, so they are described here:

- one used TF-IDF with oversampling
- one used TF-IDF and Multinomial Naive Bayes with a Streamlit app; the simple baseline in `train.py` follows its approach
