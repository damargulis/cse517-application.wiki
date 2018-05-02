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

## Results

=== Summary ===

Correlation coefficient: 0.0437

Mean absolute error: 3089.6357

Root mean squared error: 12587.4355

Relative absolute error: 96.3856 %

Root relative squared error: 108.2606 %

Total Number of Instances: 39644     

## Analysis
The summary gave us a couple of useful metrics to determine how well the linear regression estimated how many shares a certain article got. From the correlation coefficient, we see that it was not very good. The model's line had a slight positive correlation with the data, but it was not strong at all. We also see a mean absolute error of 3090 shares, which is about equal to the mean value of shares. Based on the mean errors and error percentages, it may seem that the linear regression is very inaccurate, which is true. However, this may be because linear regression is not well suited for this kind of data set. It is very difficult to predict what articles will have the most shares because there are many more variables at play than the 60 that are recorded. On top of that, there is a very large variance in the data. The mean number of shares an article receives is 3395, but the standard deviation is 11,626. Some of the most viral articles get as many as 843,000 shares. These viral articles are rare and add to the error of the model, but cannot be discounted as they are the most important points in our analysis. In conclusion, linear regression is most likely not the best method to model this data. 

# Milestone 2: Gaussian Processes

## Methods
In order to implement Gaussian Processes, we used the MATLAB library GPML. The library's main function, `gp`, can be used to train Gaussian processes. The two kernels used were a Squared Exponential kernel and a Matern Kernel. These kernels were chosen for how different they are in calculation. Using `gp`, we were able to minimize the negative log predictive density through iteration with different kernel hyperparameters. For our calculations, it was necessary to reduce the number of the instances in the data from about 36 thousand to 10 thousand. On top of that, we used two different kernels in Weka in order to take a look at a different error measure. The two kernels used in the Weka test were a Polynomial Squared Kernel and an RBF kernel. 

## Results
For the squared exponential kernel, the best hyperparameters we found resulted in a negative log predictive density of 1216. The Matern kernel resulted in the exact same value. As far as I can tell, this value is not very good and tells us that we have not yet found a good model for how many shares a certain article will get. 

For Weka: 

***
Kernel used:
  Poly Kernel: K(x,y) = <x,y>^2.0

=== Summary ===

Correlation coefficient                  0.0708

Mean absolute error                   2901.893 

Root mean squared error               5216.938 

Relative absolute error                134.2117 %

Root relative squared error            114.9526 %

Total Number of Instances             2500     

***
Compared to Linear Regression, this model had a better correlation coefficient and mean error. We believe that this means this specific Gaussian Process model is a better predictor than the linear regression model. 

***
Kernel used:
  RBF kernel: K(x,y) = e^-(0.01* <x-y,x-y>^2)
=== Summary ===

Correlation coefficient                  0.1383

Mean absolute error                   2094.9102

Root mean squared error               4494.1051

Relative absolute error                 96.889  %

Root relative squared error             99.0254 %

Total Number of Instances             2500   
***
The RBF kernel was the best model of the bunch so far, almost doubling the correlation coefficient of the Polynomial kernel and improving on every error measure listed in the summary. That being said, these errors are still very large for our data set. It still seems that Gaussian processes may not be the best method for determining the number of shares on an online article. The same issues still hold, with a few important gigantic outlier articles causing making it difficult for the prediction of other articles with normal share values.

# Milestone 3: PCA


## Results 

Data Visualization:
![](https://github.com/damargulis/cse517-application/blob/master/milestone_3/pca.png)

See [here](https://github.com/damargulis/cse517-application/blob/master/milestone_3/pca_linear.csv) for results when using the transformed data for linear regression.


For the following results, the Gaussian Processes were fed into the same Gaussian Processes method in Weka after filtering with PCA. After PCA, the eigenvectors accounted for 95% of the data. 

Used with Gaussian Processes:
Kernel used:
  Poly Kernel: K(x,y) = <x,y>^2.0

=== Summary ===

Correlation coefficient                  0.1125

Mean absolute error                   2239.5735

Root mean squared error               4618.0254

Relative absolute error                103.5796 %

Root relative squared error            101.7559 %

Total Number of Instances             2500     
 
Kernel used:
  RBF kernel: K(x,y) = e^-(0.01* <x-y,x-y>^2)

=== Summary ===

Correlation coefficient                  0.1373

Mean absolute error                   2110.5391

Root mean squared error               4500.062 

Relative absolute error                 97.6118 %

Root relative squared error             99.1566 %

Total Number of Instances             2500     
*****

Based on the visual, PCA seems to do a fairly good job of grouping the articles into distinctive groups.  However, these groups do not appear to be heavily correlated with the target labels.  The articles that failed to go viral are mostly successfully grouped together, but many of the viral articles are also placed in similar locations.  When used with a linear classifier, the transformed dataset performed even worse than the original dataset.  For Gaussian processes however, PCA seems to have helped.  Specifically for the poly kernel, error measures constantly dropped.  When using the RBF kernel, the results did not change drastically in either direction.  With or without dimensionality reduction, using Gaussian processes with the RBF kernel remains the best model tried yet for this dataset.  

# Milestone 4: Final Comparison

Using the same methods as before we re-ran each milestone to get the results below:

|                             | Linear Regression |  GP Poly  |  GP RBF  |   PC LR   |  PC Poly |  PC RBF  |
|:---------------------------:|:-----------------:|:---------:|:--------:|:---------:|:--------:|:--------:|
| Correlation Coefficient     |            0.0437 |    0.0708 |   0.1383 |    0.0118 |    0.146 |    0.122 |
| Mean Absolute Error         |           3089.63 |   2901.89 |  2094.91 |   3162.40 |  2129.41 |  2137.15 |
| Root Mean Squared Error     |          12587.43 |   5216.94 |  4494.89 |  16293.87 |  4489.72 |  4512.55 |
| Relative Absolute Error     |          96.3856% | 134.2117% |  96.889% |  98.6557% | 98.4847% | 98.8426% |
| Root Relative Squared Error |         108.2606% | 114.9526% | 99.0254% | 140.1384% | 98.9289% | 99.4319% |

For the principal components, we reduced the data to 50%, which resulted in 10 features from the original 60. 

The results are mainly the same as in the original run. Linear regression is still the worst method, even with the Principal Components, which made it markedly worse. It seems that there is enough noise and variability within the data set that it's not linearly separable. 

The two Gaussian Process Kernels gave the same results as well. The Poly Kernel was better than the Linear Regression, but the RBF Kernel was twice as good by our correlation coefficient metric. The main change we see with the 50% data loss as opposed to the 5% loss from Milestone 3 is that the poly Kernel with principal components is now the best result we have. The RBF Kernel decreased in quality with less of the data, but the Poly Kernel did a lot better. These results are not extremely surprising. It makes sense that the reduction in data would help the Poly Kernel and hurt the RBF Kernel, as the Poly Kernel is not as flexible and is more sensitive to noise. The RBF Kernel is more flexible and was able to account for noisy data, so it makes sense that performance would drop with less data to train the model on. 
