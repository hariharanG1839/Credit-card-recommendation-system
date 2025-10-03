import streamlit as st
import pandas as pd
import numpy as np
from models.ml_model import CreditCardMLModel
from utils.data_processor import DataProcessor
from utils.recommendation_engine import RecommendationEngine
from utils.database import DatabaseHandler
import os

# Page configuration
st.set_page_config(
    page_title="CredPilot - Credit Card Recommendations",
    page_icon="💳",
    layout="wide"
)

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'data_processor' not in st.session_state:
    st.session_state.data_processor = None
if 'recommendation_engine' not in st.session_state:
    st.session_state.recommendation_engine = None
if 'db_handler' not in st.session_state:
    st.session_state.db_handler = None

def initialize_system():
    """Initialize the ML model and data processing components"""
    try:
        with st.spinner("Initializing CredPilot system..."):
            # Initialize database handler
            st.session_state.db_handler = DatabaseHandler()
            
            # Initialize data processor
            st.session_state.data_processor = DataProcessor()
            
            # Load and process data
            customers_df, cards_df = st.session_state.data_processor.load_data()
            
            # Initialize and train ML model
            st.session_state.model = CreditCardMLModel()
            st.session_state.model.train(customers_df)
            
            # Initialize recommendation engine
            st.session_state.recommendation_engine = RecommendationEngine(cards_df)
            
            st.session_state.model_trained = True
            st.success("✅ CredPilot system initialized successfully!")
            
    except Exception as e:
        st.error(f"❌ Error initializing system: {str(e)}")
        return False
    return True

def main():
    # Header
    st.title("💳 CredPilot")
    st.subheader("AI-Powered Credit Card Recommendations")
    st.markdown("---")
    
    # Initialize system if not done
    if not st.session_state.model_trained:
        if not initialize_system():
            st.stop()
    
    # Sidebar for user inputs
    st.sidebar.header("📊 Your Financial Profile")
    
    # User input form
    with st.sidebar.form("user_profile"):
        st.markdown("### Personal Information")
        age = st.slider("Age", 18, 80, 35)
        monthly_salary = st.number_input("Monthly Salary (₹)", 15000, 500000, 50000, step=5000)
        
        st.markdown("### Spending Categories")
        st.caption("Rate your spending in each category (1=Low, 5=High)")
        
        shopping_spend = st.select_slider(
            "Shopping", 
            options=[1, 2, 3, 4, 5], 
            value=3,
            format_func=lambda x: ["Very Low", "Low", "Medium", "High", "Very High"][x-1]
        )
        
        dining_spend = st.select_slider(
            "Dining", 
            options=[1, 2, 3, 4, 5], 
            value=3,
            format_func=lambda x: ["Very Low", "Low", "Medium", "High", "Very High"][x-1]
        )
        
        travel_spend = st.select_slider(
            "Travel", 
            options=[1, 2, 3, 4, 5], 
            value=2,
            format_func=lambda x: ["Very Low", "Low", "Medium", "High", "Very High"][x-1]
        )
        
        fuel_spend = st.select_slider(
            "Fuel", 
            options=[1, 2, 3, 4, 5], 
            value=3,
            format_func=lambda x: ["Very Low", "Low", "Medium", "High", "Very High"][x-1]
        )
        
        st.markdown("### Lifestyle Preferences")
        lifestyle = st.selectbox(
            "Primary Lifestyle",
            ["Conservative", "Moderate", "Premium", "Luxury"]
        )
        
        card_usage = st.selectbox(
            "Expected Card Usage",
            ["Occasional", "Regular", "Frequent", "Heavy"]
        )
        
        submit_button = st.form_submit_button("🔍 Get Recommendations", use_container_width=True)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🎯 Your Personalized Recommendations")
        
        if submit_button:
            # Prepare user data
            user_data = {
                'age': age,
                'monthly_salary': monthly_salary,
                'shopping_spend': shopping_spend,
                'dining_spend': dining_spend,
                'travel_spend': travel_spend,
                'fuel_spend': fuel_spend,
                'lifestyle': lifestyle,
                'card_usage': card_usage
            }
            
            try:
                with st.spinner("Analyzing your profile and finding the best matches..."):
                    # Get ML predictions
                    predictions = st.session_state.model.predict_user_preferences(user_data)
                    
                    # Get recommendations
                    recommendations = st.session_state.recommendation_engine.get_recommendations(
                        user_data, predictions, top_n=3
                    )
                    
                    # Save query and recommendations to database
                    if st.session_state.db_handler:
                        try:
                            query_id = st.session_state.db_handler.save_query(user_data)
                            if recommendations:
                                st.session_state.db_handler.save_recommendations(query_id, recommendations)
                        except Exception as db_error:
                            st.warning(f"⚠️ Could not save to history: {str(db_error)}")
                
                if recommendations:
                    st.success(f"🎉 Found {len(recommendations)} perfect matches for your profile!")
                    
                    # Display recommendations
                    for i, (card, score, category) in enumerate(recommendations, 1):
                        with st.container():
                            # Card header with ranking
                            col_rank, col_title = st.columns([1, 4])
                            with col_rank:
                                st.markdown(f"### #{i}")
                            with col_title:
                                st.markdown(f"### {card['card_name']}")
                                st.markdown(f"**{category}** • Match Score: {score:.1%}")
                            
                            # Card details
                            col_details1, col_details2 = st.columns(2)
                            
                            with col_details1:
                                st.markdown("**💰 Financial Details**")
                                st.write(f"• Annual Fee: ₹{card['annual_fee']:,}")
                                st.write(f"• Min Income: ₹{card['min_income']:,}")
                                st.write(f"• Category: {card['category']}")
                            
                            with col_details2:
                                st.markdown("**🎁 Rewards & Benefits**")
                                st.write(f"• {card['primary_benefit']}")
                                st.write(f"• Cashback: {card['cashback_rate']}%")
                                st.write(f"• Bonus: {card['signup_bonus']}")
                            
                            # Highlight special features
                            if card['annual_fee'] == 0:
                                st.success("✨ **FREE CARD** - No annual fee!")
                            
                            if card['cashback_rate'] >= 2.0:
                                st.info("💰 **HIGH CASHBACK** - Excellent rewards!")
                            
                            if i < len(recommendations):
                                st.markdown("---")
                
                else:
                    st.warning("😔 No suitable cards found for your profile. Please try adjusting your criteria.")
                    
            except Exception as e:
                st.error(f"❌ Error generating recommendations: {str(e)}")
        
        else:
            # Welcome message
            st.info("👈 Please fill out your financial profile in the sidebar to get personalized credit card recommendations.")
            
            # Show some sample benefits
            st.markdown("### 🌟 What CredPilot Offers")
            
            col_benefit1, col_benefit2, col_benefit3 = st.columns(3)
            
            with col_benefit1:
                st.markdown("""
                **🤖 AI-Powered Matching**
                
                Our machine learning algorithm analyzes your spending patterns and financial profile to find the perfect credit card match.
                """)
            
            with col_benefit2:
                st.markdown("""
                **📊 Comprehensive Analysis**
                
                We consider your salary, age, spending categories, and lifestyle to provide truly personalized recommendations.
                """)
            
            with col_benefit3:
                st.markdown("""
                **🎯 Top 3 Matches**
                
                Get the best 2-3 credit card options ranked by suitability, with detailed benefits and eligibility information.
                """)
    
    with col2:
        st.header("📈 Profile Summary")
        
        if submit_button:
            # Show user profile summary
            st.markdown("### Your Financial Profile")
            
            # Create a simple profile visualization
            profile_data = {
                'Age': age,
                'Monthly Income': f"₹{monthly_salary:,}",
                'Lifestyle': lifestyle,
                'Card Usage': card_usage
            }
            
            for key, value in profile_data.items():
                st.metric(key, value)
            
            st.markdown("### Spending Pattern")
            spending_data = {
                'Shopping': shopping_spend,
                'Dining': dining_spend,
                'Travel': travel_spend,
                'Fuel': fuel_spend
            }
            
            # Show spending as a simple bar chart
            st.bar_chart(spending_data)
        
        else:
            st.markdown("""
            ### 💡 Tips for Better Recommendations
            
            **Be Accurate**: Provide realistic information about your income and spending habits.
            
            **Consider Usage**: Think about how often you'll actually use the credit card.
            
            **Lifestyle Match**: Choose the lifestyle category that best represents your spending preferences.
            
            **Review All Options**: Each recommendation comes with detailed benefits - review them carefully!
            """)
    
    # History Section
    st.markdown("---")
    st.header("📜 Query History")
    
    if st.session_state.db_handler:
        try:
            # Get statistics
            stats = st.session_state.db_handler.get_statistics()
            
            # Display statistics
            col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
            with col_stat1:
                st.metric("Total Queries", stats.get('total_queries', 0))
            with col_stat2:
                st.metric("Total Recommendations", stats.get('total_recommendations', 0))
            with col_stat3:
                st.metric("Avg Age", f"{stats.get('avg_age', 0):.0f}")
            with col_stat4:
                st.metric("Avg Salary", f"₹{stats.get('avg_salary', 0):,.0f}")
            
            # Show recent queries
            st.markdown("### Recent Queries")
            history = st.session_state.db_handler.get_query_history(limit=5)
            
            if history:
                for query in history:
                    with st.expander(f"Query #{query['id']} - {query['created_at'].strftime('%Y-%m-%d %H:%M')}"):
                        col_h1, col_h2 = st.columns(2)
                        
                        with col_h1:
                            st.write(f"**Age:** {query['age']}")
                            st.write(f"**Salary:** ₹{query['monthly_salary']:,}")
                            st.write(f"**Lifestyle:** {query['lifestyle']}")
                            st.write(f"**Card Usage:** {query['card_usage']}")
                        
                        with col_h2:
                            st.write(f"**Shopping:** {query['shopping_spend']}/5")
                            st.write(f"**Dining:** {query['dining_spend']}/5")
                            st.write(f"**Travel:** {query['travel_spend']}/5")
                            st.write(f"**Fuel:** {query['fuel_spend']}/5")
                        
                        # Show recommendations for this query
                        recs = st.session_state.db_handler.get_recommendations_for_query(query['id'])
                        if recs:
                            st.markdown("**Recommendations:**")
                            for i, rec in enumerate(recs, 1):
                                st.write(f"{i}. {rec['card_name']} ({rec['recommendation_category']}) - Score: {rec['match_score']:.1%}")
            else:
                st.info("No query history yet. Make your first recommendation above!")
        
        except Exception as e:
            st.warning(f"Could not load history: {str(e)}")
    else:
        st.info("Database not initialized. History feature unavailable.")

if __name__ == "__main__":
    main()
