Welcome to the GenNet-multi-omic wiki!

Since there is not a one-size fits all solution for most multi-omics data, one should preprocess the him/herself. For this multi-omic network one needs to provide two inputs: methylation and gene-expression data. However, all types of inputs can be used as long as you can group your inputs per gene.

## Data format:

Prepare the following files:

* Methylation.h5
* GeneExpression.h5

Each colum is an input feature and each row is an individual. This should be preprocessed data. 

>[!NOTE]
> For a cohort-wise cross-validation, normalize per cohort. Take care that you standardize/normalize the training data and not the training and test data together!

* ytrain_<phenotype>_<fold>.csv, yval_<phenotype>_<fold>.csv, ytest_<phenotype>_<fold>.csv

Prepare a split in the data for training, validation and test for each fold. Fill in <phenotype> with your phenotype name. These .csv files should contain a column **labels** for the ground truth annotations and a column **row** with the indices of the individual in the .h5 files. Other columns should contain covariates. 




 