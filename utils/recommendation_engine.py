import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any

class RecommendationEngine:
    """
    Credit card recommendation engine that combines ML predictions
    with rule-based matching to provide personalized recommendations
    """
    
    def __init__(self, cards_df):
        self.cards_df = cards_df
        self.category_weights = {
            'Cashback': {'shopping_spend': 0.3, 'dining_spend': 0.2, 'travel_spend': 0.1, 'fuel_spend': 0.2},
            'Travel': {'shopping_spend': 0.1, 'dining_spend': 0.2, 'travel_spend': 0.5, 'fuel_spend': 0.1},
            'Dining': {'shopping_spend': 0.1, 'dining_spend': 0.5, 'travel_spend': 0.1, 'fuel_spend': 0.1},
            'Shopping': {'shopping_spend': 0.5, 'dining_spend': 0.1, 'travel_spend': 0.1, 'fuel_spend': 0.1},
            'Fuel': {'shopping_spend': 0.1, 'dining_spend': 0.1, 'travel_spend': 0.2, 'fuel_spend': 0.5},
            'Basic': {'shopping_spend': 0.2, 'dining_spend': 0.2, 'travel_spend': 0.2, 'fuel_spend': 0.2},
            'Premium': {'shopping_spend': 0.2, 'dining_spend': 0.2, 'travel_spend': 0.3, 'fuel_spend': 0.1},
            'Business': {'shopping_spend': 0.3, 'dining_spend': 0.2, 'travel_spend': 0.3, 'fuel_spend': 0.2}
        }
    
    def get_recommendations(self, user_data: Dict, ml_predictions: Dict, top_n: int = 3) -> List[Tuple]:
        """
        Get top N credit card recommendations based on user profile and ML predictions
        
        Args:
            user_data: Dictionary containing user profile information
            ml_predictions: Dictionary containing ML model predictions
            top_n: Number of top recommendations to return
            
        Returns:
            List of tuples containing (card_info, match_score, recommendation_category)
        """
        
        # Filter cards based on eligibility
        eligible_cards = self._filter_eligible_cards(user_data)
        
        if eligible_cards.empty:
            return []
        
        # Calculate match scores for each card
        scored_cards = []
        
        for _, card in eligible_cards.iterrows():
            # Calculate base matching score
            base_score = self._calculate_base_score(user_data, card)
            
            # Apply ML prediction boost
            ml_boost = self._calculate_ml_boost(card, ml_predictions)
            
            # Calculate lifestyle compatibility
            lifestyle_score = self._calculate_lifestyle_compatibility(user_data, card)
            
            # Calculate final score
            final_score = (base_score * 0.4) + (ml_boost * 0.4) + (lifestyle_score * 0.2)
            
            # Determine recommendation category
            rec_category = self._get_recommendation_category(card, user_data)
            
            scored_cards.append((card.to_dict(), final_score, rec_category))
        
        # Sort by score and return top N
        scored_cards.sort(key=lambda x: x[1], reverse=True)
        
        return scored_cards[:top_n]
    
    def _filter_eligible_cards(self, user_data: Dict) -> pd.DataFrame:
        """Filter cards based on user's income eligibility"""
        monthly_income = user_data.get('monthly_salary', 0)
        annual_income = monthly_income * 12
        
        # Filter by minimum income requirement
        eligible_cards = self.cards_df[self.cards_df['min_income'] <= annual_income].copy()
        
        # Additional filtering based on lifestyle
        lifestyle = user_data.get('lifestyle', 'Conservative')
        if lifestyle == 'Conservative':
            # Conservative users prefer lower fees
            eligible_cards = eligible_cards[eligible_cards['annual_fee'] <= 2000]
        elif lifestyle == 'Moderate':
            # Moderate users accept reasonable fees
            eligible_cards = eligible_cards[eligible_cards['annual_fee'] <= 5000]
        # Premium and Luxury users see all eligible cards
        
        return eligible_cards
    
    def _calculate_base_score(self, user_data: Dict, card: pd.Series) -> float:
        """Calculate base matching score based on spending patterns and card features"""
        score = 0.0
        
        # Get user spending preferences
        spending_scores = {
            'shopping_spend': user_data.get('shopping_spend', 3),
            'dining_spend': user_data.get('dining_spend', 3),
            'travel_spend': user_data.get('travel_spend', 3),
            'fuel_spend': user_data.get('fuel_spend', 3)
        }
        
        # Get category weights for this card
        card_category = card.get('category', 'Basic')
        weights = self.category_weights.get(card_category, self.category_weights['Basic'])
        
        # Calculate weighted spending alignment
        for spend_type, weight in weights.items():
            user_spend = spending_scores.get(spend_type, 3)
            score += (user_spend / 5.0) * weight
        
        # Bonus for high cashback rates
        cashback_rate = card.get('cashback_rate', 0)
        if cashback_rate >= 2.0:
            score += 0.2
        elif cashback_rate >= 1.5:
            score += 0.1
        
        # Penalty for high annual fees (unless user is premium/luxury)
        annual_fee = card.get('annual_fee', 0)
        lifestyle = user_data.get('lifestyle', 'Conservative')
        
        if lifestyle in ['Conservative', 'Moderate'] and annual_fee > 1000:
            score -= 0.1 * (annual_fee / 1000)
        
        # Bonus for free cards for conservative users
        if lifestyle == 'Conservative' and annual_fee == 0:
            score += 0.3
        
        return min(max(score, 0.0), 1.0)  # Clamp between 0 and 1
    
    def _calculate_ml_boost(self, card: pd.Series, ml_predictions: Dict) -> float:
        """Calculate boost based on ML predictions"""
        if not ml_predictions or 'top_prediction' not in ml_predictions:
            return 0.5  # Neutral if no ML prediction
        
        card_category = card.get('category', 'Basic').lower()
        top_prediction = ml_predictions.get('top_prediction', '').lower()
        confidence = ml_predictions.get('confidence', 0.5)
        
        # Direct category match
        if card_category == top_prediction:
            return confidence
        
        # Partial matches
        prediction_mapping = {
            'cashback': ['cashback', 'shopping'],
            'travel': ['travel', 'premium'],
            'dining': ['dining'],
            'premium': ['premium', 'travel'],
            'basic': ['basic'],
            'fuel': ['fuel']
        }
        
        for pred_key, card_categories in prediction_mapping.items():
            if top_prediction == pred_key and card_category in card_categories:
                return confidence * 0.8
        
        # Get probability for specific category if available
        if top_prediction in ml_predictions:
            return ml_predictions[top_prediction]
        
        return 0.3  # Low boost for non-matching predictions
    
    def _calculate_lifestyle_compatibility(self, user_data: Dict, card: pd.Series) -> float:
        """Calculate how well the card matches user's lifestyle"""
        lifestyle = user_data.get('lifestyle', 'Conservative')
        card_segment = card.get('target_segment', 'Conservative')
        card_usage = user_data.get('card_usage', 'Occasional')
        
        # Lifestyle compatibility matrix
        lifestyle_compatibility = {
            ('Conservative', 'Conservative'): 1.0,
            ('Conservative', 'Moderate'): 0.7,
            ('Conservative', 'Premium'): 0.3,
            ('Conservative', 'Luxury'): 0.1,
            ('Moderate', 'Conservative'): 0.8,
            ('Moderate', 'Moderate'): 1.0,
            ('Moderate', 'Premium'): 0.7,
            ('Moderate', 'Luxury'): 0.3,
            ('Premium', 'Conservative'): 0.5,
            ('Premium', 'Moderate'): 0.8,
            ('Premium', 'Premium'): 1.0,
            ('Premium', 'Luxury'): 0.8,
            ('Luxury', 'Conservative'): 0.2,
            ('Luxury', 'Moderate'): 0.4,
            ('Luxury', 'Premium'): 0.9,
            ('Luxury', 'Luxury'): 1.0
        }
        
        compatibility = lifestyle_compatibility.get((lifestyle, card_segment), 0.5)
        
        # Adjust based on expected card usage
        usage_bonus = {
            'Occasional': {'annual_fee': 0, 'bonus': 0.1},
            'Regular': {'annual_fee': 2000, 'bonus': 0.0},
            'Frequent': {'annual_fee': 5000, 'bonus': -0.1},
            'Heavy': {'annual_fee': float('inf'), 'bonus': -0.2}
        }
        
        if card_usage in usage_bonus:
            if card.get('annual_fee', 0) <= usage_bonus[card_usage]['annual_fee']:
                compatibility += usage_bonus[card_usage]['bonus']
        
        return min(max(compatibility, 0.0), 1.0)
    
    def _get_recommendation_category(self, card: pd.Series, user_data: Dict) -> str:
        """Determine the recommendation category/label for the card"""
        annual_fee = card.get('annual_fee', 0)
        cashback_rate = card.get('cashback_rate', 0)
        card_category = card.get('category', 'Basic')
        monthly_salary = user_data.get('monthly_salary', 50000)
        
        # Determine category labels
        if annual_fee == 0:
            return "🎉 Best Free Card"
        elif cashback_rate >= 2.5:
            return "💰 Best Cashback Card"
        elif card_category.lower() == 'travel':
            return "✈️ Best Travel Card"
        elif card_category.lower() == 'premium' or annual_fee >= 5000:
            return "⭐ Best Premium Card"
        elif card_category.lower() == 'dining':
            return "🍽️ Best Dining Card"
        elif card_category.lower() == 'shopping':
            return "🛍️ Best Shopping Card"
        elif card_category.lower() == 'fuel':
            return "⛽ Best Fuel Card"
        elif monthly_salary <= 35000:
            return "🌟 Best Starter Card"
        else:
            return "💳 Recommended Card"
    
    def get_card_comparison(self, card_ids: List[int]) -> pd.DataFrame:
        """Get a comparison table for multiple cards"""
        if not card_ids:
            return pd.DataFrame()
        
        comparison_cards = self.cards_df[self.cards_df['card_id'].isin(card_ids)].copy()
        
        # Select key comparison columns
        comparison_columns = [
            'card_name', 'category', 'annual_fee', 'min_income',
            'cashback_rate', 'primary_benefit', 'signup_bonus'
        ]
        
        return comparison_cards[comparison_columns]
    
    def get_category_recommendations(self, category: str, user_income: int, top_n: int = 3) -> List[Dict]:
        """Get top cards in a specific category"""
        category_cards = self.cards_df[
            (self.cards_df['category'].str.lower() == category.lower()) &
            (self.cards_df['min_income'] <= user_income * 12)
        ].copy()
        
        if category_cards.empty:
            return []
        
        # Sort by cashback rate and benefits
        category_cards = category_cards.sort_values(['cashback_rate', 'annual_fee'], ascending=[False, True])
        
        return category_cards.head(top_n).to_dict('records')
