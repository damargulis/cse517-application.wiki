Partners:
Daniel Margulis
damargulis
Adam Epstein
a.epstein

# Milestone 1: Dataset & Linear Classifier

## Dataset:
The dataset that we chose to use comprises of metadata about articles posted to mashable.com.  Also included is the amount of shares that each article received in social media.  The intended goal of analyzing this data is to create a model that can predict which articles will go viral, i.e. predict how many shares an article will get.  There are 60 different attributes in the data set that correspond to key words used, day of the week posted, and article sentiment analysis. These attributes hopefully will help us predict the number of shares an article gets.

See description.csv for descriptive statitics about the dataset

See linear.csv for output and statistics of a linear regression classifier, including 10-fold cross-validation

Analysis was done using python, numpy, and sklearn
Run analysis with `python3 analysis.py`

Additionally, we used the linear regression function in Weka to compare and confirm our results. 

## Results:
=== Summary ===

Correlation coefficient: 0.0437

Mean absolute error: 3089.6357

Root mean squared error: 12587.4355

Relative absolute error: 96.3856 %

Root relative squared error: 108.2606 %

Total Number of Instances: 39644     

## Analysis
The summary gave us a couple of useful metrics to determine how well the linear regression estimated how many shares a certain article got. From the correlation coefficient, we see that it was not very good. The model's line had a slight positive correlation with the data, but it was not strong at all. We also see a mean absolute error of 3090 shares, which is about equal to the mean value of shares. Based on the mean errors and error percentages, it may seem that the linear regression is very inaccurate, which is true. However, this may be because linear regression is not well suited for this kind of data set. It is very difficult to predict what articles will have the most shares because there are many more variables at play than the 60 that are recorded. On top of that, there is a very large variance in the data. The mean number of shares an article receives is 3395, but the standard deviation is 11,626. Some of the most viral articles get as many as 843,000 shares. These viral articles are rare and add to the error of the model, but cannot be discounted as they are the most important points in our analysis. In conclusion, linear regression is most likely not the best method to model this data. 

# Milestone 2: Gaussian Process

## Methods
In order to implement Gaussian Processes, we used the MATLAB library GPML. The library's main function, `gp`, can be used to train Gaussian processes. The two kernels used were a Squared Exponential kernel and a Matern Kernel. These kernels were chosen for how different they are in calculation. Using `gp`, we were able to minimize the negative log predictive density through iteration with different kernel hyperparameters. For our calculations, it was necessary to reduce the number of the instances in the data from about 36 thousand to 10 thousand.

##Results

For the squared exponential kernel, the best hyperparameters we found resulted in a negative log predictive density of 1216. 