import pandas as pd
import numpy as np
import os

class DataProcessor:
    """
    Data processing utility for loading and preprocessing
    customer and credit card datasets
    """
    
    def __init__(self):
        self.customers_df = None
        self.cards_df = None
        
    def load_data(self):
        """Load customer and credit card datasets"""
        try:
            # Load customer data
            customers_path = 'data/customers.csv'
            if os.path.exists(customers_path):
                self.customers_df = pd.read_csv(customers_path)
                print(f"Loaded {len(self.customers_df)} customer records")
            else:
                raise FileNotFoundError(f"Customer data file not found: {customers_path}")
            
            # Load credit card data
            cards_path = 'data/credit_cards.csv'
            if os.path.exists(cards_path):
                self.cards_df = pd.read_csv(cards_path)
                print(f"Loaded {len(self.cards_df)} credit card records")
            else:
                raise FileNotFoundError(f"Credit card data file not found: {cards_path}")
            
            # Process and validate data
            self._process_customer_data()
            self._process_card_data()
            
            return self.customers_df, self.cards_df
            
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            raise
    
    def _process_customer_data(self):
        """Process and validate customer data"""
        if self.customers_df is None:
            return
        
        # Check for required columns
        required_columns = [
            'customer_id', 'age', 'monthly_salary', 'shopping_spend',
            'dining_spend', 'travel_spend', 'fuel_spend', 'lifestyle',
            'card_usage', 'preferred_card_type'
        ]
        
        missing_columns = [col for col in required_columns if col not in self.customers_df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns in customer data: {missing_columns}")
        
        # Data validation and cleaning
        self.customers_df = self.customers_df.dropna()
        
        # Validate age range
        self.customers_df = self.customers_df[
            (self.customers_df['age'] >= 18) & (self.customers_df['age'] <= 80)
        ]
        
        # Validate salary range
        self.customers_df = self.customers_df[
            (self.customers_df['monthly_salary'] >= 10000) & 
            (self.customers_df['monthly_salary'] <= 1000000)
        ]
        
        # Validate spending scores (1-5 scale)
        spending_columns = ['shopping_spend', 'dining_spend', 'travel_spend', 'fuel_spend']
        for col in spending_columns:
            self.customers_df = self.customers_df[
                (self.customers_df[col] >= 1) & (self.customers_df[col] <= 5)
            ]
        
        print(f"Customer data processed. Final records: {len(self.customers_df)}")
    
    def _process_card_data(self):
        """Process and validate credit card data"""
        if self.cards_df is None:
            return
        
        # Check for required columns
        required_columns = [
            'card_id', 'card_name', 'category', 'annual_fee', 'min_income',
            'cashback_rate', 'primary_benefit', 'signup_bonus', 'target_segment', 'best_for'
        ]
        
        missing_columns = [col for col in required_columns if col not in self.cards_df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns in credit card data: {missing_columns}")
        
        # Data validation and cleaning
        self.cards_df = self.cards_df.dropna()
        
        # Validate fee range
        self.cards_df = self.cards_df[self.cards_df['annual_fee'] >= 0]
        
        # Validate income range
        self.cards_df = self.cards_df[
            (self.cards_df['min_income'] >= 10000) & 
            (self.cards_df['min_income'] <= 1000000)
        ]
        
        # Validate cashback rate
        self.cards_df = self.cards_df[
            (self.cards_df['cashback_rate'] >= 0) & 
            (self.cards_df['cashback_rate'] <= 10)
        ]
        
        print(f"Credit card data processed. Final records: {len(self.cards_df)}")
    
    def get_customer_statistics(self):
        """Get basic statistics about customer data"""
        if self.customers_df is None:
            return {}
        
        stats = {
            'total_customers': len(self.customers_df),
            'avg_age': self.customers_df['age'].mean(),
            'avg_salary': self.customers_df['monthly_salary'].mean(),
            'lifestyle_distribution': self.customers_df['lifestyle'].value_counts().to_dict(),
            'card_type_preferences': self.customers_df['preferred_card_type'].value_counts().to_dict()
        }
        
        return stats
    
    def get_card_statistics(self):
        """Get basic statistics about credit card data"""
        if self.cards_df is None:
            return {}
        
        stats = {
            'total_cards': len(self.cards_df),
            'free_cards': len(self.cards_df[self.cards_df['annual_fee'] == 0]),
            'avg_cashback_rate': self.cards_df['cashback_rate'].mean(),
            'category_distribution': self.cards_df['category'].value_counts().to_dict(),
            'avg_min_income': self.cards_df['min_income'].mean()
        }
        
        return stats
    
    def filter_cards_by_eligibility(self, user_income):
        """Filter credit cards based on user's income eligibility"""
        if self.cards_df is None:
            return pd.DataFrame()
        
        eligible_cards = self.cards_df[self.cards_df['min_income'] <= user_income].copy()
        return eligible_cards
    
    def get_cards_by_category(self, category):
        """Get credit cards filtered by category"""
        if self.cards_df is None:
            return pd.DataFrame()
        
        return self.cards_df[self.cards_df['category'].str.lower() == category.lower()].copy()
    
    def search_cards(self, search_term):
        """Search credit cards by name or benefits"""
        if self.cards_df is None:
            return pd.DataFrame()
        
        search_term = search_term.lower()
        mask = (
            self.cards_df['card_name'].str.lower().str.contains(search_term) |
            self.cards_df['primary_benefit'].str.lower().str.contains(search_term) |
            self.cards_df['best_for'].str.lower().str.contains(search_term)
        )
        
        return self.cards_df[mask].copy()
