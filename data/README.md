# Matrix inputs

[Wine Quality](https://doi.org/10.24432/C56S3T) by P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis (2009), UCI Machine Learning Repository. `uci_wine_white.npz` contains the 4,898 white-wine samples in their original order with 11 binary64 features each. [Wine and Ridge factors](../experiments/operators/wine.py) use these features.

[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository. `digits.npz` contains the scikit-learn test subset in original order, with 1,797 samples and 64 unsigned-byte pixel counts per sample. See the [Digits operator](../experiments/operators/digits.py).

Both datasets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Labels were removed and the features were converted to NumPy archives. The grid and PDE operators are synthetic.
