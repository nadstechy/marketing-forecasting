"""
LangChain Integration for Marketing Analysis System
Demonstrates orchestration of marketing analysis workflow using modern LangChain API
"""

from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
import json
import os
import sys

# Ensure imports work
sys.path.append(os.path.dirname(__file__))

from src.data_generator import generate_marketing_spends_data, save_data
from src.forecast_model import MarketingForecastModel

# State management
_shared_data = {'data': None, 'model': MarketingForecastModel(), 'simulated': None}

@tool
def generate_marketing_data(n_months: int = 24) -> str:
    """
    Generate synthetic marketing spends data (TV, Digital, Print, Radio) with target sales.
    
    Args:
        n_months: Number of months to generate (default: 24)
        
    Returns:
        Status message confirming data generation
    """
    try:
        _shared_data['data'] = generate_marketing_spends_data(n_months)
        filepath = save_data(_shared_data['data'], f'marketing_spends_{n_months}m.csv')
        
        avg_sales = _shared_data['data']['target_sales'].mean()
        total_spend = (_shared_data['data'][['tv_spends', 'digital_spends', 'print_spends', 'radio_spends']].sum(axis=1)).mean()
        
        return f"✅ Generated {n_months} months of data. Avg monthly sales: ${avg_sales:,.2f}k. Avg total spend: ${total_spend:,.2f}k. Saved to {filepath}"
    except Exception as e:
        return f"❌ Error: {str(e)}"

@tool
def perform_linear_regression() -> str:
    """
    Fit a linear regression model to understand how marketing spends affect sales.
    Calculates coefficients for each marketing channel (TV, Digital, Print, Radio).
    
    Returns:
        Model coefficients and R² scores
    """
    try:
        if _shared_data['data'] is None:
            return "❌ Error: No data available. Generate data first."
        
        metrics = _shared_data['model'].fit(_shared_data['data'])
        
        return (
            f"✅ Linear Regression Model Trained!\n\n"
            f"Performance:\n"
            f"  - Training R²: {metrics['train_r2']:.4f}\n"
            f"  - Testing R²: {metrics['test_r2']:.4f}\n\n"
            f"Coefficients (Impact of each $1k spent on sales):\n"
            f"  - TV: ${metrics['coefficients']['tv_spends']:.4f}\n"
            f"  - Digital: ${metrics['coefficients']['digital_spends']:.4f}\n"
            f"  - Print: ${metrics['coefficients']['print_spends']:.4f}\n"
            f"  - Radio: ${metrics['coefficients']['radio_spends']:.4f}\n\n"
            f"Intercept: {metrics['intercept']:.4f}"
        )
    except Exception as e:
        return f"❌ Error: {str(e)}"

@tool
def run_forecast_simulation(n_months: int = 12) -> str:
    """
    Simulate forecast for the next N months using the trained model.
    Applies linear transformation coefficients to project future sales.
    
    Args:
        n_months: Number of months to forecast (default: 12)
        
    Returns:
        Forecast summary
    """
    try:
        if _shared_data['data'] is None:
            return "❌ Error: No data available. Generate data first."
        
        if not _shared_data['model'].is_fitted:
            return "❌ Error: Model not trained. Run regression first."
        
        _shared_data['simulated'] = _shared_data['model'].simulate_next_months(
            _shared_data['data'], n_months
        )
        
        avg_forecast = _shared_data['simulated']['target_sales'].mean()
        
        return f"✅ Simulated {n_months}-month forecast. Projected avg monthly sales: ${avg_forecast:,.2f}k"
    except Exception as e:
        return f"❌ Error: {str(e)}"

@tool
def marketing_roi_analysis() -> str:
    """
    Analyze marketing channel effectiveness and ROI.
    
    Returns:
        Detailed ROI comparison across channels
    """
    try:
        if not _shared_data['model'].is_fitted:
            return "❌ Error: Model not trained."
        
        coefs = _shared_data['model'].model.coef_
        channels = ['TV', 'Digital', 'Print', 'Radio']
        
        sorted_channels = sorted(zip(channels, coefs), key=lambda x: x[1], reverse=True)
        
        analysis = "📊 Marketing Channel ROI Analysis\n" + "=" * 40 + "\n\n"
        analysis += "Effectiveness Ranking (Return per $1k spent):\n\n"
        
        for i, (channel, coeff) in enumerate(sorted_channels, 1):
            roi = coeff * 100  # ROI as percentage
            analysis += f"{i}. {channel:8s}: ${coeff:.4f} per $1k ({roi:+.1f}% ROI)\n"
        
        total_impact = sum(coefs)
        analysis += f"\nTotal Marketing Impact: ${total_impact:.4f} per $1k across all channels\n"
        
        return analysis
    except Exception as e:
        return f"❌ Error: {str(e)}"

class MarketingLangChainSystem:
    """
    LangChain-powered Marketing Analysis System
    Demonstrates agent-based workflow orchestration
    """
    
    def __init__(self, model_name: str = "kimi-k2.5:cloud"):
        self.model_name = model_name
        self.tools = [
            generate_marketing_data,
            perform_linear_regression,
            run_forecast_simulation,
            marketing_roi_analysis
        ]
        self.agent = None
        self._setup_agent()
    
    def _setup_agent(self):
        """Configure the LangChain agent"""
        try:
            llm = ChatOllama(
                model=self.model_name,
                temperature=0,
                base_url="http://localhost:11434"
            )
            
            prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content="""You are a Marketing Analysis AI that helps with:
1. Generating synthetic marketing spend data
2. Training linear regression models
3. Simulating sales forecasts
4. Analyzing marketing ROI

You have access to tools that perform these tasks. Use them as needed to fulfill user requests.
"""),
                HumanMessage(content="{input}"),
            ])
            
            try:
                agent = create_tool_calling_agent(llm, self.tools, prompt)
                self.agent = AgentExecutor(agent=agent, tools=self.tools, verbose=True)
                print("✅ Agent initialized with tool-calling capability")
            except Exception as e:
                print(f"ℹ️ Falling back to direct execution mode: {e}")
                self.agent = None
        except Exception as e:
            print(f"⚠️ Could not initialize LLM: {e}")
            self.agent = None
    
    def run_workflow(self, instructions: str = None):
        """Run the complete marketing analysis workflow"""
        print("\n" + "=" * 60)
        print("🚀 Marketing Analysis Workflow")
        print("=" * 60 + "\n")
        
        # Step 1: Generate data
        print("📊 STEP 1: Generating Marketing Data")
        print("-" * 40)
        print(generate_marketing_data.invoke({"n_months": 24}))
        
        # Step 2: Train model
        print("\n🤖 STEP 2: Training Linear Regression Model")
        print("-" * 40)
        print(perform_linear_regression.invoke({}))
        
        # Step 3: ROI Analysis
        print("\n💡 STEP 3: Analyzing ROI")
        print("-" * 40)
        print(marketing_roi_analysis.invoke({}))
        
        # Step 4: Forecast
        print("\n🔮 STEP 4: Simulating 12-Month Forecast")
        print("-" * 40)
        print(run_forecast_simulation.invoke({"n_months": 12}))
        
        print("\n" + "=" * 60)
        print("✅ Workflow Complete!")
        print("=" * 60)
        print("\nGenerated files:")
        print("  - data/marketing_spends_24m.csv")
        print("  - data/forecast...")

def main():
    """Run the LangChain integration demo"""
    print("\n🎯 LangChain Marketing Analysis Integration")
    print("Connecting to local Ollama model...\n")
    
    system = MarketingLangChainSystem()
    system.run_workflow()

if __name__ == "__main__":
    main()