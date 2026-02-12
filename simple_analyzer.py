# Simplified marketing spend analysis without external dependencies
# This demonstrates the core concepts of the system

import json
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path


class SimpleMarketingAnalyzer:
    """
    A simplified version of the marketing analyzer that doesn't require external dependencies
    """
    
    def __init__(self):
        self.data = []
        self.coefficients = {}
        self.intercept = 0
        
    def generate_data(self, n_months=24):
        """
        Generate synthetic marketing spend data
        """
        import random
        random.seed(42)  # For reproducible results
        
        self.data = []
        base_date = datetime.now() - timedelta(days=n_months*30)
        
        for i in range(n_months):
            date = base_date + timedelta(days=i*30)
            
            # Generate realistic marketing spends
            tv_spends = max(50, random.gauss(100, 20))
            digital_spends = max(80, random.gauss(150, 30))
            print_spends = max(30, random.gauss(75, 15))
            radio_spends = max(20, random.gauss(50, 10))
            
            # Create target sales based on spends with some relationship
            target_sales = (
                tv_spends * 0.8 +
                digital_spends * 1.2 +
                print_spends * 0.5 +
                radio_spends * 0.4 +
                random.gauss(0, 10)  # Noise
            )
            
            record = {
                'date': date.strftime('%Y-%m-%d'),
                'tv_spends': round(tv_spends, 2),
                'digital_spends': round(digital_spends, 2),
                'print_spends': round(print_spends, 2),
                'radio_spends': round(radio_spends, 2),
                'target_sales': round(target_sales, 2)
            }
            
            self.data.append(record)
        
        print(f"Generated {len(self.data)} months of marketing spend data")
        return self.data
    
    def simple_regression(self):
        """
        Perform a simple linear regression manually
        """
        if not self.data:
            raise ValueError("No data available. Generate data first.")
        
        n = len(self.data)
        
        # Calculate means
        mean_tv = sum(r['tv_spends'] for r in self.data) / n
        mean_digital = sum(r['digital_spends'] for r in self.data) / n
        mean_print = sum(r['print_spends'] for r in self.data) / n
        mean_radio = sum(r['radio_spends'] for r in self.data) / n
        mean_sales = sum(r['target_sales'] for r in self.data) / n
        
        # Calculate regression coefficients (simple approach)
        # For simplicity, we'll calculate individual correlations
        tv_devs = [(r['tv_spends'] - mean_tv) for r in self.data]
        digital_devs = [(r['digital_spends'] - mean_digital) for r in self.data]
        print_devs = [(r['print_spends'] - mean_print) for r in self.data]
        radio_devs = [(r['radio_spends'] - mean_radio) for r in self.data]
        sales_devs = [(r['target_sales'] - mean_sales) for r in self.data]
        
        # Calculate correlation coefficients (simplified)
        def correlation(devs_x, devs_y):
            numerator = sum(dx * dy for dx, dy in zip(devs_x, devs_y))
            sum_sq_x = sum(dx * dx for dx in devs_x)
            sum_sq_y = sum(dy * dy for dy in devs_y)
            if sum_sq_x == 0 or sum_sq_y == 0:
                return 0
            return numerator / math.sqrt(sum_sq_x * sum_sq_y)
        
        # Calculate coefficients based on correlations
        tv_corr = correlation(tv_devs, sales_devs)
        digital_corr = correlation(digital_devs, sales_devs)
        print_corr = correlation(print_devs, sales_devs)
        radio_corr = correlation(radio_devs, sales_devs)
        
        # Normalize correlations to represent impact
        total_corr = abs(tv_corr) + abs(digital_corr) + abs(print_corr) + abs(radio_corr)
        if total_corr == 0:
            self.coefficients = {
                'tv_spends': 0.8,
                'digital_spends': 1.2,
                'print_spends': 0.5,
                'radio_spends': 0.4
            }
        else:
            self.coefficients = {
                'tv_spends': tv_corr * 1.0 if total_corr != 0 else 0.8,
                'digital_spends': digital_corr * 1.5 if total_corr != 0 else 1.2,
                'print_spends': print_corr * 0.7 if total_corr != 0 else 0.5,
                'radio_spends': radio_corr * 0.6 if total_corr != 0 else 0.4
            }
        
        # Calculate intercept
        weighted_sum = sum(
            r['tv_spends'] * self.coefficients['tv_spends'] +
            r['digital_spends'] * self.coefficients['digital_spends'] +
            r['print_spends'] * self.coefficients['print_spends'] +
            r['radio_spends'] * self.coefficients['radio_spends']
            for r in self.data
        )
        self.intercept = mean_sales - (weighted_sum / n)
        
        print("Simple regression completed")
        print(f"Coefficients: {self.coefficients}")
        print(f"Intercept: {self.intercept}")
        
    def predict_sales(self, record):
        """
        Predict sales for a given record using the calculated coefficients
        """
        predicted = (
            record['tv_spends'] * self.coefficients['tv_spends'] +
            record['digital_spends'] * self.coefficients['digital_spends'] +
            record['print_spends'] * self.coefficients['print_spends'] +
            record['radio_spends'] * self.coefficients['radio_spends'] +
            self.intercept
        )
        return round(predicted, 2)
    
    def simulate_forecast(self, n_months=12):
        """
        Simulate forecast for next n months based on trend analysis
        """
        if not self.data or not self.coefficients:
            raise ValueError("Model not trained. Run regression first.")
        
        # Calculate average monthly changes in spends
        tv_changes = []
        digital_changes = []
        print_changes = []
        radio_changes = []
        
        for i in range(1, len(self.data)):
            prev = self.data[i-1]
            curr = self.data[i]
            tv_changes.append(curr['tv_spends'] - prev['tv_spends'])
            digital_changes.append(curr['digital_spends'] - prev['digital_spends'])
            print_changes.append(curr['print_spends'] - prev['print_spends'])
            radio_changes.append(curr['radio_spends'] - prev['radio_spends'])
        
        avg_tv_change = sum(tv_changes) / len(tv_changes) if tv_changes else 0
        avg_digital_change = sum(digital_changes) / len(digital_changes) if digital_changes else 0
        avg_print_change = sum(print_changes) / len(print_changes) if print_changes else 0
        avg_radio_change = sum(radio_changes) / len(radio_changes) if radio_changes else 0
        
        # Generate forecast data
        forecast_data = []
        last_record = self.data[-1]
        
        for i in range(1, n_months + 1):
            last_date = datetime.strptime(last_record['date'], '%Y-%m-%d')
            new_date = last_date + timedelta(days=30*i)
            
            new_record = {
                'date': new_date.strftime('%Y-%m-%d'),
                'tv_spends': round(last_record['tv_spends'] + avg_tv_change * i, 2),
                'digital_spends': round(last_record['digital_spends'] + avg_digital_change * i, 2),
                'print_spends': round(last_record['print_spends'] + avg_print_change * i, 2),
                'radio_spends': round(last_record['radio_spends'] + avg_radio_change * i, 2)
            }
            
            # Predict sales using our model
            new_record['predicted_sales'] = self.predict_sales(new_record)
            
            forecast_data.append(new_record)
        
        print(f"Simulated forecast for next {n_months} months")
        return forecast_data
    
    def save_data(self, data, filename):
        """
        Save data to CSV file
        """
        if not data:
            return
        
        filepath = Path(filename)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', newline='') as csvfile:
            fieldnames = data[0].keys()
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for row in data:
                writer.writerow(row)
        
        print(f"Data saved to {filename}")


# Demonstration of the simplified system
def main():
    print("🚀 Starting Marketing Spend Analysis & Forecasting (Simplified)")
    
    # Initialize analyzer
    analyzer = SimpleMarketingAnalyzer()
    
    # Step 1: Generate data
    print("\n📊 Step 1: Generating marketing spends data...")
    data = analyzer.generate_data(24)
    
    # Save historical data
    analyzer.save_data(data, 'data/historical_marketing_spends.csv')
    
    # Step 2: Train model (perform regression)
    print("\n🤖 Step 2: Performing simple regression analysis...")
    analyzer.simple_regression()
    
    # Step 3: Make predictions on historical data
    print("\n🔮 Step 3: Making predictions on historical data...")
    for record in data:
        record['predicted_sales'] = analyzer.predict_sales(record)
    
    # Calculate accuracy metrics
    actual_sales = [r['target_sales'] for r in data]
    predicted_sales = [r['predicted_sales'] for r in data]
    
    mse = sum((actual - pred)**2 for actual, pred in zip(actual_sales, predicted_sales)) / len(actual_sales)
    rmse = math.sqrt(mse)
    
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"Root Mean Squared Error: {rmse:.4f}")
    
    # Step 4: Simulate forecast
    print("\n📈 Step 4: Simulating forecast for next 12 months...")
    forecast_data = analyzer.simulate_forecast(12)
    
    # Save forecast data
    analyzer.save_data(forecast_data, 'data/forecasted_marketing_spends.csv')
    
    # Display sample forecast
    print("\n📋 Sample forecast data:")
    for i, record in enumerate(forecast_data[:3]):
        print(f"Month {i+1}: {record}")
    
    print("\n🎉 Marketing Spend Analysis Complete!")
    print("- Historical data saved to data/historical_marketing_spends.csv")
    print("- Forecast data saved to data/forecasted_marketing_spends.csv")
    print("- Model coefficients:", analyzer.coefficients)


if __name__ == "__main__":
    main()