import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer, KNNImputer
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class SECOMDataCleaner:
    """
    Data cleaning class for UCI SECOM semiconductor manufacturing dataset.
    Handles missing values, outliers, feature selection, and class imbalance.
    """
    
    def __init__(self, data_path=None, secom_data=None, secom_labels=None):
        """
        Initialize the data cleaner.
        
        Parameters:
        data_path (str): Path to the dataset directory
        secom_data (DataFrame): Pre-loaded SECOM data
        secom_labels (DataFrame): Pre-loaded SECOM labels
        """
        self.data_path = data_path
        self.secom_data = secom_data
        self.secom_labels = secom_labels
        self.cleaned_data = None
        self.cleaning_report = {}
        
    def load_data(self):
        """Load SECOM data from CSV file."""
        if self.secom_data is None:
            if self.data_path is None:
                raise ValueError("Either provide data_path or pre-loaded dataframe")
            
            print("Loading SECOM dataset...")
            try:
                # Load the single CSV file
                self.secom_data = pd.read_csv(f"{self.data_path}/uci-secom.csv")
                print(f"Successfully loaded uci-secom.csv")
            except FileNotFoundError:
                # Try without path if data_path is current directory
                try:
                    self.secom_data = pd.read_csv("uci-secom.csv")
                    print(f"Successfully loaded uci-secom.csv from current directory")
                except FileNotFoundError:
                    raise FileNotFoundError("Could not find uci-secom.csv file. Please check the path.")
        
        # Check if target column exists, if not assume last column is target
        if 'target' not in self.secom_data.columns:
            # Assume the last column is the target
            target_col = self.secom_data.columns[-1]
            self.secom_data = self.secom_data.rename(columns={target_col: 'target'})
        
        print(f"Data loaded successfully!")
        print(f"Shape: {self.secom_data.shape}")
        print(f"Features: {self.secom_data.shape[1] - 1}")
        
        return self.secom_data
    
    def analyze_data_quality(self):
        """Analyze data quality and generate initial statistics."""
        print("\n" + "="*50)
        print("DATA QUALITY ANALYSIS")
        print("="*50)
        
        # Basic info
        print(f"Dataset shape: {self.secom_data.shape}")
        print(f"Number of features: {self.secom_data.shape[1] - 1}")
        print(f"Number of samples: {self.secom_data.shape[0]}")
        
        # Target distribution
        target_counts = self.secom_data['target'].value_counts()
        print(f"\nTarget distribution:")
        print(f"Pass (0): {target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(self.secom_data)*100:.1f}%)")
        print(f"Fail (1): {target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(self.secom_data)*100:.1f}%)")
        
        # Missing values analysis
        feature_cols = [col for col in self.secom_data.columns if col != 'target']
        missing_counts = self.secom_data[feature_cols].isnull().sum()
        missing_percentage = (missing_counts / len(self.secom_data)) * 100
        
        print(f"\nMissing values summary:")
        print(f"Features with missing values: {(missing_counts > 0).sum()}")
        print(f"Features with >50% missing: {(missing_percentage > 50).sum()}")
        print(f"Features with >90% missing: {(missing_percentage > 90).sum()}")
        
        # Store analysis results
        self.cleaning_report['original_shape'] = self.secom_data.shape
        self.cleaning_report['missing_features'] = (missing_counts > 0).sum()
        self.cleaning_report['high_missing_features'] = (missing_percentage > 50).sum()
        self.cleaning_report['target_distribution'] = target_counts.to_dict()
        
        return missing_counts, missing_percentage
    
    def remove_high_missing_features(self, threshold=0.5):
        """Remove features with missing values above threshold."""
        print(f"\nRemoving features with >{threshold*100}% missing values...")
        
        feature_cols = [col for col in self.secom_data.columns if col != 'target']
        missing_percentage = self.secom_data[feature_cols].isnull().sum() / len(self.secom_data)
        
        cols_to_remove = missing_percentage[missing_percentage > threshold].index.tolist()
        cols_to_keep = [col for col in self.secom_data.columns if col not in cols_to_remove]
        
        print(f"Removing {len(cols_to_remove)} features with >{threshold*100}% missing values")
        
        self.secom_data = self.secom_data[cols_to_keep]
        self.cleaning_report['removed_high_missing'] = len(cols_to_remove)
        
        return self.secom_data
    
    def remove_zero_variance_features(self):
        """Remove features with zero or near-zero variance."""
        print("\nRemoving zero/near-zero variance features...")
        
        feature_cols = [col for col in self.secom_data.columns if col != 'target']
        
        # Calculate variance for non-null values
        variances = self.secom_data[feature_cols].var()
        zero_var_cols = variances[variances == 0].index.tolist()
        
        # Also check for near-zero variance (very small non-zero variance)
        near_zero_var_cols = variances[(variances > 0) & (variances < 1e-10)].index.tolist()
        
        cols_to_remove = zero_var_cols + near_zero_var_cols
        cols_to_keep = [col for col in self.secom_data.columns if col not in cols_to_remove]
        
        print(f"Removing {len(cols_to_remove)} zero/near-zero variance features")
        
        self.secom_data = self.secom_data[cols_to_keep]
        self.cleaning_report['removed_zero_variance'] = len(cols_to_remove)
        
        return self.secom_data
    
    def handle_missing_values(self, strategy='knn', k_neighbors=5):
        """
        Handle missing values using various strategies.
        
        Parameters:
        strategy (str): 'mean', 'median', 'mode', 'knn', 'drop'
        k_neighbors (int): Number of neighbors for KNN imputation
        """
        print(f"\nHandling missing values using {strategy} strategy...")
        
        feature_cols = [col for col in self.secom_data.columns if col != 'target']
        
        if strategy == 'drop':
            # Drop rows with any missing values
            initial_rows = len(self.secom_data)
            self.secom_data = self.secom_data.dropna()
            print(f"Dropped {initial_rows - len(self.secom_data)} rows with missing values")
            
        elif strategy == 'knn':
            # KNN Imputation
            imputer = KNNImputer(n_neighbors=k_neighbors)
            self.secom_data[feature_cols] = imputer.fit_transform(self.secom_data[feature_cols])
            print(f"Applied KNN imputation with {k_neighbors} neighbors")
            
        else:
            # Simple imputation strategies
            if strategy == 'mean':
                imputer = SimpleImputer(strategy='mean')
            elif strategy == 'median':
                imputer = SimpleImputer(strategy='median')
            elif strategy == 'mode':
                imputer = SimpleImputer(strategy='most_frequent')
            
            self.secom_data[feature_cols] = imputer.fit_transform(self.secom_data[feature_cols])
            print(f"Applied {strategy} imputation")
        
        self.cleaning_report['imputation_strategy'] = strategy
        
        return self.secom_data
    
    def detect_and_handle_outliers(self, method='iqr', factor=1.5):
        """
        Detect and handle outliers.
        
        Parameters:
        method (str): 'iqr', 'zscore', 'isolation'
        factor (float): Multiplier for IQR method or threshold for z-score
        """
        print(f"\nDetecting outliers using {method} method...")
        
        feature_cols = [col for col in self.secom_data.columns if col != 'target']
        outlier_indices = set()
        
        if method == 'iqr':
            for col in feature_cols:
                Q1 = self.secom_data[col].quantile(0.25)
                Q3 = self.secom_data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - factor * IQR
                upper_bound = Q3 + factor * IQR
                
                col_outliers = self.secom_data[
                    (self.secom_data[col] < lower_bound) | 
                    (self.secom_data[col] > upper_bound)
                ].index
                outlier_indices.update(col_outliers)
        
        elif method == 'zscore':
            from scipy import stats
            z_scores = np.abs(stats.zscore(self.secom_data[feature_cols], nan_policy='omit'))
            outlier_indices = set(np.where(z_scores > factor)[0])
        
        print(f"Found {len(outlier_indices)} outlier samples")
        
        # Cap outliers instead of removing them to preserve data
        if method == 'iqr' and len(outlier_indices) > 0:
            for col in feature_cols:
                Q1 = self.secom_data[col].quantile(0.25)
                Q3 = self.secom_data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - factor * IQR
                upper_bound = Q3 + factor * IQR
                
                self.secom_data[col] = self.secom_data[col].clip(
                    lower=lower_bound, upper=upper_bound
                )
        
        self.cleaning_report['outliers_detected'] = len(outlier_indices)
        
        return self.secom_data
    
    def scale_features(self, method='standard'):
        """
        Scale features using various methods.
        
        Parameters:
        method (str): 'standard', 'minmax', 'robust'
        """
        print(f"\nScaling features using {method} scaling...")
        
        feature_cols = [col for col in self.secom_data.columns if col != 'target']
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
        elif method == 'robust':
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
        
        self.secom_data[feature_cols] = scaler.fit_transform(self.secom_data[feature_cols])
        
        self.cleaning_report['scaling_method'] = method
        
        return self.secom_data
    
    def remove_highly_correlated_features(self, threshold=0.95):
        """Remove highly correlated features."""
        print(f"\nRemoving features with correlation > {threshold}...")
        
        feature_cols = [col for col in self.secom_data.columns if col != 'target']
        
        # Calculate correlation matrix
        corr_matrix = self.secom_data[feature_cols].corr().abs()
        
        # Find highly correlated pairs
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Find features to drop
        to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > threshold)]
        
        print(f"Removing {len(to_drop)} highly correlated features")
        
        cols_to_keep = [col for col in self.secom_data.columns if col not in to_drop]
        self.secom_data = self.secom_data[cols_to_keep]
        
        self.cleaning_report['removed_correlated'] = len(to_drop)
        
        return self.secom_data
    
    def clean_data(self, 
                   missing_threshold=0.5,
                   imputation_strategy='knn',
                   outlier_method='iqr',
                   scaling_method='standard',
                   correlation_threshold=0.95,
                   remove_correlated=True):
        """
        Complete data cleaning pipeline.
        
        Parameters:
        missing_threshold (float): Threshold for removing features with missing values
        imputation_strategy (str): Strategy for handling missing values
        outlier_method (str): Method for outlier detection
        scaling_method (str): Method for feature scaling
        correlation_threshold (float): Threshold for removing correlated features
        remove_correlated (bool): Whether to remove highly correlated features
        """
        print("Starting comprehensive data cleaning pipeline...")
        print("="*60)
        
        # Step 1: Analyze initial data quality
        self.analyze_data_quality()
        
        # Step 2: Remove features with too many missing values
        self.remove_high_missing_features(threshold=missing_threshold)
        
        # Step 3: Remove zero variance features
        self.remove_zero_variance_features()
        
        # Step 4: Handle missing values
        self.handle_missing_values(strategy=imputation_strategy)
        
        # Step 5: Handle outliers
        self.detect_and_handle_outliers(method=outlier_method)
        
        # Step 6: Remove highly correlated features
        if remove_correlated:
            self.remove_highly_correlated_features(threshold=correlation_threshold)
        
        # Step 7: Scale features
        self.scale_features(method=scaling_method)
        
        # Final summary
        self.print_cleaning_summary()
        
        self.cleaned_data = self.secom_data
        return self.cleaned_data
    
    def print_cleaning_summary(self):
        """Print summary of cleaning operations."""
        print("\n" + "="*60)
        print("DATA CLEANING SUMMARY")
        print("="*60)
        
        print(f"Original shape: {self.cleaning_report['original_shape']}")
        print(f"Final shape: {self.secom_data.shape}")
        
        features_removed = (
            self.cleaning_report.get('removed_high_missing', 0) +
            self.cleaning_report.get('removed_zero_variance', 0) +
            self.cleaning_report.get('removed_correlated', 0)
        )
        
        print(f"Features removed: {features_removed}")
        print(f"Features remaining: {self.secom_data.shape[1] - 1}")
        
        print(f"\nCleaning operations performed:")
        print(f"- Removed high missing features: {self.cleaning_report.get('removed_high_missing', 0)}")
        print(f"- Removed zero variance features: {self.cleaning_report.get('removed_zero_variance', 0)}")
        print(f"- Imputation strategy: {self.cleaning_report.get('imputation_strategy', 'None')}")
        print(f"- Outliers detected: {self.cleaning_report.get('outliers_detected', 0)}")
        print(f"- Scaling method: {self.cleaning_report.get('scaling_method', 'None')}")
        print(f"- Removed correlated features: {self.cleaning_report.get('removed_correlated', 0)}")
        
        # Final target distribution
        target_counts = self.secom_data['target'].value_counts()
        print(f"\nFinal target distribution:")
        print(f"Pass (0): {target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(self.secom_data)*100:.1f}%)")
        print(f"Fail (1): {target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(self.secom_data)*100:.1f}%)")
    
    def save_cleaned_data(self, filepath='cleaned_secom_data.csv'):
        """Save cleaned data to CSV file."""
        if self.cleaned_data is not None:
            self.cleaned_data.to_csv(filepath, index=False)
            print(f"\nCleaned data saved to: {filepath}")
        else:
            print("No cleaned data to save. Run clean_data() first.")
    
    def get_feature_importance_data(self):
        """Prepare data for feature importance analysis."""
        if self.cleaned_data is not None:
            X = self.cleaned_data.drop('target', axis=1)
            y = self.cleaned_data['target']
            return X, y
        else:
            print("No cleaned data available. Run clean_data() first.")
            return None, None

# Example usage
def main():
    """Example of how to use the SECOM Data Cleaner."""
    
    # Method 1: Load from file path
    # cleaner = SECOMDataCleaner(data_path='path/to/secom/dataset')
    # data = cleaner.load_data()
    
    # Method 2: Use with pre-loaded data (for Kaggle/Jupyter environments)
    # Assuming you have loaded the data as secom_data and secom_labels
    # cleaner = SECOMDataCleaner(secom_data=secom_data, secom_labels=secom_labels)
    
    # Clean the data with default parameters
    # cleaned_data = cleaner.clean_data()
    
    # Or customize the cleaning process
    # cleaned_data = cleaner.clean_data(
    #     missing_threshold=0.6,
    #     imputation_strategy='median',
    #     outlier_method='zscore',
    #     scaling_method='robust',
    #     correlation_threshold=0.9
    # )
    
    # Save cleaned data
    # cleaner.save_cleaned_data('secom_cleaned.csv')
    
    # Get data ready for machine learning
    # X, y = cleaner.get_feature_importance_data()
    
    pass

if __name__ == "__main__":
    main()