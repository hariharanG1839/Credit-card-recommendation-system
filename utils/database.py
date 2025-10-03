import psycopg2
import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Any

class DatabaseHandler:
    """
    Database handler for storing user queries and recommendation history
    """
    
    def __init__(self):
        self.database_url = os.environ.get('DATABASE_URL')
        if not self.database_url:
            raise ValueError("DATABASE_URL environment variable not set")
        
        self._create_tables()
    
    def _get_connection(self):
        """Get a database connection"""
        return psycopg2.connect(self.database_url)
    
    def _create_tables(self):
        """Create necessary database tables if they don't exist"""
        create_queries_table = """
        CREATE TABLE IF NOT EXISTS user_queries (
            id SERIAL PRIMARY KEY,
            age INTEGER NOT NULL,
            monthly_salary INTEGER NOT NULL,
            shopping_spend INTEGER NOT NULL,
            dining_spend INTEGER NOT NULL,
            travel_spend INTEGER NOT NULL,
            fuel_spend INTEGER NOT NULL,
            lifestyle VARCHAR(50) NOT NULL,
            card_usage VARCHAR(50) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        
        create_recommendations_table = """
        CREATE TABLE IF NOT EXISTS recommendations (
            id SERIAL PRIMARY KEY,
            query_id INTEGER REFERENCES user_queries(id) ON DELETE CASCADE,
            card_id INTEGER NOT NULL,
            card_name VARCHAR(255) NOT NULL,
            category VARCHAR(100) NOT NULL,
            match_score FLOAT NOT NULL,
            recommendation_category VARCHAR(255),
            annual_fee INTEGER,
            cashback_rate FLOAT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        
        create_indexes = """
        CREATE INDEX IF NOT EXISTS idx_queries_created_at ON user_queries(created_at);
        CREATE INDEX IF NOT EXISTS idx_recommendations_query_id ON recommendations(query_id);
        """
        
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(create_queries_table)
                    cur.execute(create_recommendations_table)
                    cur.execute(create_indexes)
                    conn.commit()
            print("Database tables created successfully")
        except Exception as e:
            print(f"Error creating tables: {str(e)}")
            raise
    
    def save_query(self, user_data: Dict) -> int:
        """
        Save a user query to the database
        
        Args:
            user_data: Dictionary containing user profile information
            
        Returns:
            The ID of the saved query
        """
        query = """
        INSERT INTO user_queries (
            age, monthly_salary, shopping_spend, dining_spend,
            travel_spend, fuel_spend, lifestyle, card_usage
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
        """
        
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, (
                        user_data['age'],
                        user_data['monthly_salary'],
                        user_data['shopping_spend'],
                        user_data['dining_spend'],
                        user_data['travel_spend'],
                        user_data['fuel_spend'],
                        user_data['lifestyle'],
                        user_data['card_usage']
                    ))
                    query_id = cur.fetchone()[0]
                    conn.commit()
                    return query_id
        except Exception as e:
            print(f"Error saving query: {str(e)}")
            raise
    
    def save_recommendations(self, query_id: int, recommendations: List[tuple]) -> bool:
        """
        Save recommendations to the database
        
        Args:
            query_id: The ID of the user query
            recommendations: List of tuples containing (card_info, match_score, rec_category)
            
        Returns:
            True if successful, False otherwise
        """
        query = """
        INSERT INTO recommendations (
            query_id, card_id, card_name, category, match_score,
            recommendation_category, annual_fee, cashback_rate
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
        """
        
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    for card_info, score, rec_category in recommendations:
                        cur.execute(query, (
                            query_id,
                            card_info['card_id'],
                            card_info['card_name'],
                            card_info['category'],
                            float(score),
                            rec_category,
                            card_info['annual_fee'],
                            card_info['cashback_rate']
                        ))
                    conn.commit()
            return True
        except Exception as e:
            print(f"Error saving recommendations: {str(e)}")
            return False
    
    def get_query_history(self, limit: int = 10) -> List[Dict]:
        """
        Get recent query history
        
        Args:
            limit: Maximum number of queries to retrieve
            
        Returns:
            List of query dictionaries
        """
        query = """
        SELECT id, age, monthly_salary, shopping_spend, dining_spend,
               travel_spend, fuel_spend, lifestyle, card_usage, created_at
        FROM user_queries
        ORDER BY created_at DESC
        LIMIT %s;
        """
        
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, (limit,))
                    rows = cur.fetchall()
                    
                    queries = []
                    for row in rows:
                        queries.append({
                            'id': row[0],
                            'age': row[1],
                            'monthly_salary': row[2],
                            'shopping_spend': row[3],
                            'dining_spend': row[4],
                            'travel_spend': row[5],
                            'fuel_spend': row[6],
                            'lifestyle': row[7],
                            'card_usage': row[8],
                            'created_at': row[9]
                        })
                    
                    return queries
        except Exception as e:
            print(f"Error getting query history: {str(e)}")
            return []
    
    def get_recommendations_for_query(self, query_id: int) -> List[Dict]:
        """
        Get recommendations for a specific query
        
        Args:
            query_id: The ID of the query
            
        Returns:
            List of recommendation dictionaries
        """
        query = """
        SELECT id, card_id, card_name, category, match_score,
               recommendation_category, annual_fee, cashback_rate, created_at
        FROM recommendations
        WHERE query_id = %s
        ORDER BY match_score DESC;
        """
        
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, (query_id,))
                    rows = cur.fetchall()
                    
                    recommendations = []
                    for row in rows:
                        recommendations.append({
                            'id': row[0],
                            'card_id': row[1],
                            'card_name': row[2],
                            'category': row[3],
                            'match_score': row[4],
                            'recommendation_category': row[5],
                            'annual_fee': row[6],
                            'cashback_rate': row[7],
                            'created_at': row[8]
                        })
                    
                    return recommendations
        except Exception as e:
            print(f"Error getting recommendations: {str(e)}")
            return []
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics"""
        queries = """
        SELECT 
            COUNT(*) as total_queries,
            AVG(age) as avg_age,
            AVG(monthly_salary) as avg_salary,
            COUNT(DISTINCT lifestyle) as lifestyle_types
        FROM user_queries;
        """
        
        rec_query = """
        SELECT COUNT(*) as total_recommendations
        FROM recommendations;
        """
        
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(queries)
                    query_stats = cur.fetchone()
                    
                    cur.execute(rec_query)
                    rec_stats = cur.fetchone()
                    
                    return {
                        'total_queries': query_stats[0] if query_stats else 0,
                        'avg_age': float(query_stats[1]) if query_stats and query_stats[1] else 0,
                        'avg_salary': float(query_stats[2]) if query_stats and query_stats[2] else 0,
                        'lifestyle_types': query_stats[3] if query_stats else 0,
                        'total_recommendations': rec_stats[0] if rec_stats else 0
                    }
        except Exception as e:
            print(f"Error getting statistics: {str(e)}")
            return {}
