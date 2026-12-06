### Conclusions:

    
With regards to accuracy, the null_model and untuned comeback_forest model are essentially the same. The null model has a *test MSE of .2585*, and the untuned comeback_forest classification model has a test *MSE of .2553*. The null model is comparable in accuracy to this untuned model for this dataset because comebacks (draw or better if down at half time) only occur about 25% of the time across all datapoints.

The null model achieves this accuracy by always assuming that there will not be a comeback all the time, as indicated by the confusion matrix (under null accuracy). Fortunately, the untuned comeback_forest confusion matrix shows that the model is attempting to classify both categories, but has many wrong predictions from guessing "no comeback" when there was one. It did correctly identify 12% of comebacks, which I would attribute to the very "no comeback" biased data.

Following this, the metric of Area Under the Receiver Operating Characteristic Curve score, (AUC-ROC score) was found for both the null_model and the comeback_forest model. The AUC-ROC score, in more detail, computes an integral of the ROC curve and yields a value between 0 and 1, showing how well a model can discriminate between binary classes across all classification thresholds. It is a way to quaitify a confusion table in one number. I decided to research and calculate this metric due to the very similar MSEs to verify that the comeback_forest model was in fact doing some predicting and not just randomly guessing. Thankfully the comeback_forest model's ROC-AUC score was .7172, indicating the comeback_forest model is doing some prediction with the given features, much more than the "comeback" assumption of the null model, which yields an AUC-ROC score of .5.

I also decided to sample a single tree in the forest for an idea of what it might look like, and based on what I can see, the singular tree is very extensive and most likely overfit. It is reproduced every time the script runs, and has a high DPI so the first 5 node levels of this tree are readable.

After seeing these results, the comeback_forest model clearlyneeds to be tuned, which is where K fold cross validation (KFCV) comes in to help optimize the current model. I chose to test how the min_samples_leaf and max_features parameters of the RandomForestClassifier method might optimize the comeback_forest model, at a classification threshold of .5. If the model yields a classifcation percentage higher than .5, the observation is classified as "no comeback" and if the observation is less than .5, the observation is classified as a comeback. The min_samples_leaf parameter defines how many training sample rows are allowed in one leaf. I figured this would help tun the flexibility of the model, as more samples per leaf would consider more data and give lower variance/high bias, and less samples per leaf allows for higher flexibility/low variance. Differing values for max_depth do not need to be considered because the bias/variance tradeoff is already being tuned through min_samples_leaf at a more specific level. The max_features parameter defines how many random features will be considered at each node, which is another flexibility tuning switch, as less features per node would increase flexibility. At face value based on MSE, the null_model does out-perform the best_model

The best model from KFCV is the best_model, which was found to have the following parameters:  
1. Test ROC-AUC score of .7323, greater than null_model (.5) and untuned comeback_forest (.7172)
2. Correct non- comeback prediction percentage of 59% (9796 correct / 16601 total) @ .5 threshold
3. Correct comeback prediction percentage of 75% (4322 correct / 5790 total) @ .5 threshold
4. Total classifcation error rate: 36.95%
5. Correct classification rate: 63.05%
6. Optimum number of random features per node is 8
7. Optimum minimum number of samples per leaf is 200