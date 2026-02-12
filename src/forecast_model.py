import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

class MarketingForecastModel:
    def __init__(self):
        self.model = LinearRegression()
        self.is_fitted = False
        
    def prepare_features(self, df):
        """Prepare features for the model"""
        feature_columns = ['tv_spends', 'digital_spends', 'print_spends', 'radio_spends']
        X = df[feature_columns]
        y = df['target_sales']
        return X, y
    
    def fit(self, df):
        """Fit the linear regression model"""
        X, y = self.prepare_features(df)
        
        # Split the data (use 80% for training)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Fit the model
        self.model.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred_train = self.model.predict(X_train)
        y_pred_test = self.model.predict(X_test)
        
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        
        print(f"Training R² Score: {train_r2:.4f}")
        print(f"Testing R² Score: {test_r2:.4f}")
        
        self.is_fitted = True
        
        return {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'coefficients': dict(zip(['tv_spends', 'digital_spends', 'print_spends', 'radio_spends'], self.model.coef_)),
            'intercept': self.model.intercept_
        }
    
    def predict(self, df):
        """Make predictions using the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X, _ = self.prepare_features(df)
        predictions = self.model.predict(X)
        
        return predictions
    
    def simulate_next_months(self, df, n_months=12):
        """Simulate forecast for next n months"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making simulations")
        
        # Calculate average monthly growth rate for each marketing channel
        recent_data = df.tail(6)  # Last 6 months
        
        avg_growth_rates = {}
        for col in ['tv_spends', 'digital_spends', 'print_spends', 'radio_spends']:
            recent_values = recent_data[col].values
            growth_rate = np.mean([
                (recent_values[i+1] - recent_values[i]) / recent_values[i] 
                for i in range(len(recent_values)-1)
            ])
            avg_growth_rates[col] = growth_rate
        
        # Generate simulated data for next n months
        last_date = df['date'].max()
        simulated_dates = []
        simulated_data = []
        
        for i in range(1, n_months + 1):
            next_date = last_date + pd.DateOffset(months=i)
            simulated_dates.append(next_date)
            
            # Calculate next month's spends based on growth rates
            last_month_spends = df.iloc[-1] if i == 1 else simulated_data[-1]
            
            next_month = {}
            for col in ['tv_spends', 'digital_spends', 'print_spends', 'radio_spends']:
                growth_factor = 1 + avg_growth_rates[col]
                next_month[col] = last_month_spends[col] * growth_factor
            
            # Apply coefficients to predict sales
            predicted_sales = (
                next_month['tv_spends'] * self.model.coef_[0] +
                next_month['digital_spends'] * self.model.coef_[1] +
                next_month['print_spends'] * self.model.coef_[2] +
                next_month['radio_spends'] * self.model.coef_[3] +
                self.model.intercept_
            )
            
            next_month['target_sales'] = predicted_sales
            simulated_data.append(next_month)
        
        # Create DataFrame for simulated data
        sim_df = pd.DataFrame(simulated_data)
        sim_df['date'] = simulated_dates
        
        return sim_df
    
    def visualize_results(self, original_df, predictions, simulated_df):
        """Create visualizations for actual vs forecast"""
        # Combine original and simulated data
        combined_df = pd.concat([original_df[['date', 'target_sales']], 
                                simulated_df[['date', 'target_sales']]], 
                               ignore_index=True)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Actual vs Predicted Sales', 'Marketing Spend Distribution',
                           'Sales Forecast (Next 12 Months)', 'S-Curves Analysis'),
            specs=[[{"secondary_y": False}, {"type": "pie"}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Plot 1: Actual vs Predicted Sales
        fig.add_trace(
            go.Scatter(x=original_df['date'], y=original_df['target_sales'], 
                      mode='lines+markers', name='Actual Sales', line=dict(color='blue')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=original_df['date'], y=predictions, 
                      mode='lines+markers', name='Predicted Sales', line=dict(color='red')),
            row=1, col=1
        )
        
        # Plot 2: Marketing Spend Distribution (average)
        avg_spends = [
            original_df['tv_spends'].mean(),
            original_df['digital_spends'].mean(),
            original_df['print_spends'].mean(),
            original_df['radio_spends'].mean()
        ]
        spend_labels = ['TV', 'Digital', 'Print', 'Radio']
        
        fig.add_trace(
            go.Pie(labels=spend_labels, values=avg_spends, name="Avg. Marketing Spends"),
            row=1, col=2
        )
        
        # Plot 3: Sales Forecast
        fig.add_trace(
            go.Scatter(x=combined_df['date'], y=combined_df['target_sales'], 
                      mode='lines+markers', name='Sales Forecast', line=dict(color='green')),
            row=2, col=1
        )
        
        # Plot 4: S-Curve Analysis
        cumulative_actual = np.cumsum(original_df['target_sales'])
        cumulative_forecast = np.cumsum(combined_df['target_sales'])
        
        fig.add_trace(
            go.Scatter(x=list(range(len(cumulative_actual))), y=cumulative_actual, 
                      mode='lines', name='Cumulative Actual', line=dict(color='blue')),
            row=2, col=2
        )
        
        fig.add_trace(
            go.Scatter(x=list(range(len(cumulative_forecast))), y=cumulative_forecast, 
                      mode='lines', name='Cumulative Forecast', line=dict(color='green')),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(height=800, title_text="Marketing Spend Analysis Dashboard")
        
        # Save the plot
        output_dir = 'visualizations'
        os.makedirs(output_dir, exist_ok=True)
        fig.write_html(os.path.join(output_dir, "marketing_analysis_dashboard.html"))
        
        print(f"Visualization saved to {os.path.join(output_dir, 'marketing_analysis_dashboard.html')}")
        
        return fig

# Example usage
if __name__ == "__main__":
    # This would be used after loading the data
    pass