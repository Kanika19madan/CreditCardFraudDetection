import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df

def basic_info(df):
    print(df.shape)
    print(df['Class'].value_counts())

def check_missing(df):
    print(df.isnull().sum())


 