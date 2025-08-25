#import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
#from sklearn.ensemble import VotingRegressor
from sklearn.preprocessing import MinMaxScaler
#from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
#from scipy import stats

def main(infile):
    data = pd.read_csv(infile) # https://insideairbnb.com/get-the-data/

    # drop unnecessary input features that won't help with model prediction
    data.drop(['id', 'name', 'host_id', 'host_name', 'neighbourhood_group', 'license'] \
              , axis = 1, inplace = True)
    
    # Impute empty values in this col with 0, meaning 0 reviews per month
    data['reviews_per_month'] = data['reviews_per_month'].fillna(0)

    # Drop all rows where 'price' is null
    data = data.dropna(subset=['price'])
    #print(data)

    # raw data 
    plt.plot(data['price'], 'b.')
    plt.title('raw data of price')
    plt.xlabel('Listing Records')
    plt.ylabel('Price')
    plt.show()

    # Filter out outliers
    # Some prices are won't make sense
    data = data[(data['price'] < 24000)]
    plt.plot(data['price'], 'b.')
    plt.title('data of price < $24,000')
    plt.xlabel('Listing Records')
    plt.ylabel('Price')
    plt.show()

    data = data[(data['price'] < 1000) & (data['price'] > 30)]

    plt.plot(data['price'], 'b.')
    plt.title('final filtered data of price')
    plt.xlabel('Listing Records')
    plt.ylabel('Price')
    plt.show()

    # Some Airbnb min nights seem ridiculous
    #plt.plot(data['minimum_nights'], 'b.')
    #plt.show()
    data = data[data['minimum_nights'] < 200]

    # convert last_review to days since last review to have a numeric value instead
    # Allows for consistent data input (numeric values)
    data['last_review'] = pd.to_datetime(data['last_review'])
    data['days_since_last_review'] = (pd.to_datetime('today') - data['last_review']).dt.days
    data['days_since_last_review'] = data['days_since_last_review'].fillna(data['days_since_last_review'].max()) # because blank when there are 0 reviews
    data = data.drop(columns='last_review')

    # Check that there are no more null values
    print('No more null values, True/False:', data.notnull().values.all())
    #print(data)

    # Convert categorical input data into numeric data
    # aka one-hot encoding
    
    data['room_type'] = data['room_type'].map({'Entire home/apt': 0, 'Private room': 1, 'Shared room': 2})

    replacement_neighbourhood_values = {
        'Downtown': 0, 'Downtown Eastside': 1, 'Dunbar Southlands': 2, 'Fairview': 3, 'Grandview-Woodland': 4,
        'Hastings-Sunrise': 5, 'Kensington-Cedar Cottage': 6, 'Kerrisdale': 7, 'Killarney': 8, 'Kitsilano': 9,
        'Marpole': 10, 'Mount Pleasant': 11, 'Renfrew-Collingwood': 12, 'Riley Park': 13, 'Shaughnessy': 14,
        'South Cambie': 15, 'Strathcona': 16, 'Sunset': 17, 'Victoria-Fraserview': 18, 'West End': 19,
        'West Point Grey': 20, 'Arbutus Ridge': 21, 'Oakridge': 22
    }

    data['neighbourhood'] = data['neighbourhood'].map(replacement_neighbourhood_values)

    # Normalize input feature of availability over the year
    data['availability_ratio'] = data['availability_365'] / 365
    data = data.drop(columns='availability_365')

    # After all the data cleaning..
    X = data.loc[:, data.columns != 'price']
    y = data['price']

    X_train, X_valid, y_train, y_valid = train_test_split(X,y)

    model = make_pipeline(
        MinMaxScaler(), 
        RandomForestRegressor(
        n_estimators=200, 
        max_depth=10,
        min_samples_split=60,
        min_samples_leaf=40
        )
        
        #GradientBoostingRegressor(
        #n_estimators=200, 
        #max_depth=10,
        #min_samples_split=60,
        #min_samples_leaf=40,                
        #)

        #KNeighborsRegressor(100)
        
    )

    model.fit(X_train, y_train)
    print('training score:', model.score(X_train, y_train))
    print('validation score:', model.score(X_valid, y_valid))

    y_pred = model.predict(X_valid)

    #model_final = model.named_steps['randomforestregressor']


    importances = model.named_steps['randomforestregressor'].feature_importances_
    feature_names = X_train.columns

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)

    mae = mean_absolute_error(y_valid, y_pred)
    print('mae:', mae)
    #print(importance_df.head(10))
    
    
    residuals = y_valid - y_pred
    
    plt.figure(figsize=(8, 5))
    plt.scatter(y_valid, abs(residuals), alpha=0.5)
    plt.xlabel('Actual Price')
    plt.ylabel('Residual')
    plt.title('Actual Price vs its Residuals')
    plt.tight_layout()
    plt.show()
    #print(stats.linregress(y_valid, abs(residuals)).rvalue)    

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df['feature'], importance_df['importance'])
    plt.xlabel('Feature Importance')
    plt.ylabel('Feature Name')
    plt.title('Random Forest Feature Importances')
    plt.tight_layout()
    plt.show()

    

if __name__=='__main__':
    input_file = sys.argv[1]
    main(input_file)