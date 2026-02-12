"""
LangChain-powered Marketing Analysis Agent
Uses Pydantic-based tools compatible with LangChain v0.1+
"""

import pandas as pd
import json
import re
from typing import Optional
from langchain_core.tools import tool

# Import our modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_generator import generate_marketing_spends_data, save_data
from src.forecast_model import MarketingForecastModel

# Global state to maintain data between tool calls
_agent_state = {
    'data': None,
    'model': MarketingForecastModel(),
    'simulated_data': None,
    'predictions': None
}

@tool
def generate_data(n_months: int = 24) -> str:
    """
    Generate synthetic marketing spends data including TV, Digital, Print, Radio spends and Target Sales.
    
    Args:
        n_months: Number of months of historical data to generate (default: 24)
    
    Returns:
        Status message with data summary
    """
    try:
        _agent_state['data'] = generate_marketing_spends_data(n_months)
        filepath = save_data(_agent_state['data'], f'marketing_spends_{n_months}_months.csv')
        
        # Get basic stats
        avg_sales = _agent_state['data']['target_sales'].mean()
        return f"✅ Generated {len(_agent_state['data'])} months of data. Average sales: ${avg_sales:,.2f}k. Saved to {filepath}"
    except Exception as e:
        return f"❌ Error generating data: {str(e)}"

@tool
def load_data_from_csv(filepath: str) -> str:
    """
    Load marketing spends data from a CSV file.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        Status message with data summary
    """
    try:
        _agent_state['data'] = pd.read_csv(filepath)
        _agent_state['data']['date'] = pd.to_datetime(_agent_state['data']['date'])
        return f"✅ Loaded {len(_agent_state['data'])} records from {filepath}. Columns: {list(_agent_state['data'].columns)}"
    except Exception as e:
        return f"❌ Error loading data: {str(e)}"

@tool
def train_linear_regression() -> str:
    """
    Train a linear regression model on the loaded marketing spends data.
    Calculates coefficients for TV, Digital, Print, and Radio spends.
    
    Returns:
        Model performance metrics and coefficients
    """
    try:
        if _agent_state['data'] is None:
            return "❌ No data loaded. Please generate or load data first."
        
        metrics = _agent_state['model'].fit(_agent_state['data'])
        
        _agent_state['predictions'] = _agent_state['model'].predict(_agent_state['data'])
        
        return (
            f"✅ Model trained successfully!\n"
            f"   Training R²: {metrics['train_r2']:.4f}\n"
            f"   Testing R²: {metrics['test_r2']:.4f}\n"
            f"   Coefficients:\n"
            f"   - TV Spends: {metrics['coefficients']['tv_spends']:.4f}\n"
            f"   - Digital Spends: {metrics['coefficients']['digital_spends']:.4f}\n"
            f"   - Print Spends: {metrics['coefficients']['print_spends']:.4f}\n"
            f"   - Radio Spends: {metrics['coefficients']['radio_spends']:.4f}\n"
            f"   - Intercept: {metrics['intercept']:.4f}"
        )
    except Exception as e:
        return f"❌ Error training model: {str(e)}"

@tool
def predict_sales() -> str:
    """
    Make predictions using the trained model on the loaded data.
    
    Returns:
        Prediction summary
    """
    try:
        if _agent_state['data'] is None:
            return "❌ No data loaded. Please generate or load data first."
        
        if not _agent_state['model'].is_fitted:
            return "❌ Model not trained. Please train the model first."
        
        _agent_state['predictions'] = _agent_state['model'].predict(_agent_state['data'])
        avg_pred = _agent_state['predictions'].mean()
        
        return f"✅ Made predictions for {len(_agent_state['predictions'])} records. Average predicted sales: ${avg_pred:,.2f}k"
    except Exception as e:
        return f"❌ Error making predictions: {str(e)}"

@tool
def simulate_forecast(n_months: int = 12) -> str:
    """
    Simulate forecast for the next n months using the trained model coefficients
    and applying the linear transformation to project future sales.
    
    Args:
        n_months: Number of months to forecast (default: 12)
        
    Returns:
        Forecast summary
    """
    try:
        if _agent_state['data'] is None:
            return "❌ No data loaded. Please generate or load data first."
        
        if not _agent_state['model'].is_fitted:
            return "❌ Model not trained. Please train the model first."
        
        _agent_state['simulated_data'] = _agent_state['model'].simulate_next_months(
            _agent_state['data'], n_months
        )
        
        # Save forecast
        output_dir = 'data'
        os.makedirs(output_dir, exist_ok=True)
        _agent_state['simulated_data'].to_csv(
            f'{output_dir}/forecasted_marketing_spends_{n_months}_months.csv', 
            index=False
        )
        
        avg_forecast = _agent_state['simulated_data']['target_sales'].mean()
        return f"✅ Simulated {n_months} month forecast. Average predicted sales: ${avg_forecast:,.2f}k. Saved to data/ directory."
    except Exception as e:
        return f"❌ Error simulating forecast: {str(e)}"

@tool
def get_model_insights() -> str:
    """
    Get insights about the trained model including:
    - Which marketing channel has the highest ROI
    - Which channel has the lowest ROI
    - Trend analysis
    
    Returns:
        Insights summary
    """
    try:
        if not _agent_state['model'].is_fitted:
            return "❌ Model not trained. Please train the model first."
        
        coefs = _agent_state['model'].model.coef_
        channel_names = ['TV', 'Digital', 'Print', 'Radio']
        
        max_idx = coefs.argmax()
        min_idx = coefs.argmin()
        
        insights = f"""📊 Model Insights:
        
Highest ROI Channel: {channel_names[max_idx]} (coefficient: {coefs[max_idx]:.4f})
Lowest ROI Channel: {channel_names[min_idx]} (coefficient: {coefs[min_idx]:.4f})

Channel Rankings:"""
        
        sorted_channels = sorted(zip(channel_names, coefs), key=lambda x: x[1], reverse=True)
        for i, (name, coef) in enumerate(sorted_channels, 1):
            insights += f"\n{i}. {name}: {coef:.4f}"
        
        return insights
    except Exception as e:
        return f"❌ Error getting insights: {str(e)}"


class MarketingAnalysisAgent:
    """Marketing Analysis Agent with LangChain integration"""
    
    def __init__(self, model_name: str = "kimi-k2.5:cloud"):
        """
        Initialize the agent
        
        Args:
            model_name: Name of the model (for compatibility)
        """
        self.model_name = model_name
        self.tools = [
            generate_data,
            load_data_from_csv,
            train_linear_regression,
            predict_sales,
            simulate_forecast,
            get_model_insights
        ]
        self.agent = None
        self._setup_agent()
    
    def _setup_agent(self):
        """Setup the LangChain agent with tools"""
        try:
            # Try to import optional LangChain components
            from langchain.agents import AgentExecutor, create_tool_calling_agent
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.messages import SystemMessage, HumanMessage
            
            # Try to use Ollama if available
            try:
                from langchain_ollama import ChatOllama
                llm = ChatOllama(
                    model=self.model_name,
                    temperature=0,
                    base_url="http://localhost:11434"
                )
            except Exception:
                # Fallback to a simple mock
                llm = None
            
            if llm:
                # Create the prompt
                prompt = ChatPromptTemplate.from_messages([
                    SystemMessage(content="""You are a Marketing Analysis Assistant specializing in:
1. Generating synthetic marketing spend data
2. Training linear regression models
3. Making predictions and forecasting future sales
4. Providing insights on marketing channel ROI

Available channels: TV, Digital, Print, Radio

When given a task, use the appropriate tool to accomplish it. Be precise and provide numerical results.

If no data exists, start by generating data. If a model isn't trained, train it before making predictions.
"""),
                    HumanMessage(content="{input}"),
                ])
                
                try:
                    agent = create_tool_calling_agent(llm, self.tools, prompt)
                    self.agent = AgentExecutor(agent=agent, tools=self.tools, verbose=True)
                except Exception as e:
                    print(f"Note: Tool calling agent not supported: {e}")
                    self.agent = None
            else:
                self.agent = None
                
        except ImportError:
            # LangChain components not available, use direct execution
            self.agent = None
    
    def run(self, query: str) -> str:
        """
        Run the agent with a natural language query
        
        Args:
            query: Natural language query
            
        Returns:
            Agent response
        """
        if self.agent:
            try:
                result = self.agent.invoke({"input": query})
                return result["output"]
            except Exception:
                pass
        
        # Fallback: direct tool execution
        return self._direct_tool_execution(query)
    
    def _direct_tool_execution(self, query: str) -> str:
        """Execute tools directly without LLM orchestration"""
        query_lower = query.lower()
        
        if "generate" in query_lower and "data" in query_lower:
            # Extract number of months if provided
            match = re.search(r'(\d+)\s*months?', query_lower)
            n_months = int(match.group(1)) if match else 24
            return generate_data.invoke({"n_months": n_months})
        
        elif "train" in query_lower or "fit" in query_lower:
            return train_linear_regression.invoke({})
        
        elif "predict" in query_lower:
            return predict_sales.invoke({})
        
        elif "forecast" in query_lower or "simulate" in query_lower:
            match = re.search(r'(\d+)\s*months?', query_lower)
            n_months = int(match.group(1)) if match else 12
            return simulate_forecast.invoke({"n_months": n_months})
        
        elif "insight" in query_lower or "analyze" in query_lower or "roi" in query_lower:
            return get_model_insights.invoke({})
        
        elif "load" in query_lower:
            # Extract filepath
            match = re.search(r'load\s+(.+\.csv)', query_lower)
            filepath = match.group(1) if match else "data/historical_marketing_spends.csv"
            return load_data_from_csv.invoke({"filepath": filepath})
        
        else:
            return """🤖 Available Commands:

• "Generate [N] months of data" - Create synthetic marketing data
• "Load data from [filepath]" - Load existing CSV
• "Train the model" - Fit linear regression
• "Make predictions" - Predict on historical data
• "Forecast [N] months" - Simulate future sales
• "Get insights" - Analyze marketing ROI

Example: "Generate 24 months of data"
"""


def run_agent_demo():
    """Run a demonstration of the LangChain agent"""
    print("=" * 60)
    print("🤖 LangChain Marketing Analysis Agent Demo")
    print("=" * 60)
    
    agent = MarketingAnalysisAgent()
    
    print("\nThe agent is ready! Available commands:")
    print("- 'Generate [N] months of data'")
    print("- 'Train the model'")
    print("- 'Make predictions'")
    print("- 'Forecast [N] months'")
    print("- 'Get insights'")
    print("\nType 'exit' to quit\n")
    
    # Run a sample workflow automatically
    print("🎬 Running automated demo workflow...\n")
    
    steps = [
        "Generate 24 months of marketing data",
        "Train the regression model",
        "Make predictions on historical data",
        "Forecast next 12 months",
        "Get insights on marketing channels"
    ]
    
    for i, step in enumerate(steps, 1):
        print(f"\n--- Step {i}: {step} ---")
        result = agent.run(step)
        print(result)
    
    print("\n" + "=" * 60)
    print("🎉 Demo completed successfully!")
    print("=" * 60)
    print("\nFiles created:")
    print("  - data/marketing_spends_24_months.csv")
    print("  - data/forecasted_marketing_spends_12_months.csv")


if __name__ == "__main__":
    run_agent_demo()