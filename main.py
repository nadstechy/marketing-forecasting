#!/usr/bin/env python3
"""
Marketing Spend Analysis & Forecasting - Main Entry Point
Fully working demo with local Ollama integration
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path

# Ensure we're in the right directory
project_dir = Path(__file__).parent.absolute()
os.chdir(project_dir)

def ensure_directories():
    """Ensure required directories exist"""
    Path("data").mkdir(exist_ok=True)
    Path("visualizations").mkdir(exist_ok=True)

def run_streamlit_ui():
    """Launch the Streamlit UI"""
    ensure_directories()
    ui_path = project_dir / "ui" / "app.py"
    print("🚀 Launching Streamlit UI...")
    print(f"   Path: {ui_path}")
    print("   Access: http://localhost:8501\n")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ui_path)])

def run_simple_demo():
    """Run the simple analyzer demo"""
    ensure_directories()
    print("🎯 Running Simple Marketing Analyzer Demo\n")
    
    subprocess.run([sys.executable, "demo.py"])

def run_langchain_demo():
    """Run the LangChain integration demo"""
    ensure_directories()
    print("🤖 Running LangChain Integration Demo\n")
    
    try:
        subprocess.run([sys.executable, "langchain_integration.py"])
    except KeyboardInterrupt:
        print("\n👋 Demo interrupted")

def run_agent_demo():
    """Run the AI agent demo"""
    ensure_directories()
    print("🤖 Running AI Agent Demo\n")
    
    try:
        subprocess.run([sys.executable, "-c", "from agents.marketing_agent import run_agent_demo; run_agent_demo()"])
    except KeyboardInterrupt:
        print("\n👋 Agent demo interrupted")

def install_dependencies():
    """Install required packages"""
    print("📦 Installing dependencies...")
    
    req_file = project_dir / "requirements.txt"
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(req_file)])
    
    print("✅ Dependencies installed!")
    print("\nMake sure Ollama is running locally:")
    print("  ollama run kimi-k2.5:cloud")

def check_ollama():
    """Check if Ollama is running"""
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            models = response.json()
            print("✅ Ollama is running")
            print(f"   Available models: {[m['name'] for m in models.get('models', [])]}")
            return True
    except:
        pass
    
    print("⚠️  Ollama not detected on localhost:11434")
    print("   Start Ollama with: ollama run kimi-k2.5:cloud")
    return False

def run_full_workflow():
    """Run complete end-to-end workflow"""
    ensure_directories()
    
    print("=" * 60)
    print("🚀 MARKETING SPEND ANALYSIS - FULL WORKFLOW")
    print("=" * 60)
    
    from src.data_generator import generate_marketing_spends_data, save_data
    from src.forecast_model import MarketingForecastModel
    
    # Step 1: Data Generation
    print("\n📊 STEP 1: Data Generation")
    print("-" * 40)
    data = generate_marketing_spends_data(24)
    save_data(data, "marketing_spends_workflow.csv")
    print(f"   ✓ Generated {len(data)} months of data")
    print(f"   ✓ Average sales: ${data['target_sales'].mean():,.2f}k")
    
    # Step 2: Model Training
    print("\n🤖 STEP 2: Model Training")
    print("-" * 40)
    model = MarketingForecastModel()
    metrics = model.fit(data)
    print(f"   ✓ Training R²: {metrics['train_r2']:.4f}")
    print(f"   ✓ Testing R²: {metrics['test_r2']:.4f}")
    print(f"   ✓ Coefficients:")
    for channel, coef in metrics['coefficients'].items():
        print(f"      • {channel}: {coef:.4f}")
    
    # Step 3: Predictions
    print("\n🔮 STEP 3: Making Predictions")
    print("-" * 40)
    predictions = model.predict(data)
    print(f"   ✓ Made {len(predictions)} predictions")
    
    # Step 4: Forecast
    print("\n📈 STEP 4: Forecast Simulation")
    print("-" * 40)
    forecast = model.simulate_next_months(data, 12)
    forecast_path = "data/forecast_12months.csv"
    forecast.to_csv(forecast_path, index=False)
    print(f"   ✓ Simulated 12-month forecast")
    print(f"   ✓ Avg forecasted sales: ${forecast['target_sales'].mean():,.2f}k")
    print(f"   ✓ Saved to: {forecast_path}")
    
    # Step 5: Visualization
    print("\n📊 STEP 5: Creating Visualizations")
    print("-" * 40)
    model.visualize_results(data, predictions, forecast)
    print("   ✓ Dashboard created: visualizations/marketing_analysis_dashboard.html")
    
    print("\n" + "=" * 60)
    print("✅ WORKFLOW COMPLETE!")
    print("=" * 60)
    print("\nOutputs:")
    print("  • data/marketing_spends_workflow.csv")
    print("  • data/forecast_12months.csv")
    print("  • visualizations/marketing_analysis_dashboard.html")

def main():
    parser = argparse.ArgumentParser(
        description='Marketing Spend Analysis & Forecasting Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --ui              # Launch the Streamlit UI
  %(prog)s --workflow        # Run complete CLI workflow
  %(prog)s --simple          # Run simple analyzer demo
  %(prog)s --langchain       # Run LangChain integration
  %(prog)s --agent           # Run AI agent demo
  %(prog)s --install         # Install dependencies
        """
    )
    
    parser.add_argument('--ui', action='store_true', help='Launch Streamlit UI')
    parser.add_argument('--workflow', action='store_true', help='Run complete CLI workflow')
    parser.add_argument('--simple', action='store_true', help='Run simple analyzer demo')
    parser.add_argument('--langchain', action='store_true', help='Run LangChain demo')
    parser.add_argument('--agent', action='store_true', help='Run AI agent demo')
    parser.add_argument('--install', action='store_true', help='Install dependencies')
    parser.add_argument('--check', action='store_true', help='Check Ollama status')
    
    args = parser.parse_args()
    
    if args.install:
        install_dependencies()
    elif args.check:
        check_ollama()
    elif args.ui:
        run_streamlit_ui()
    elif args.workflow:
        run_full_workflow()
    elif args.simple:
        run_simple_demo()
    elif args.langchain:
        run_langchain_demo()
    elif args.agent:
        run_agent_demo()
    else:
        # Default: show menu
        print("=" * 60)
        print("🎯 Marketing Spend Analysis & Forecasting")
        print("=" * 60)
        print("\nChoose an option:\n")
        print("  1. Launch Streamlit UI (--ui)")
        print("  2. Run CLI Workflow (--workflow)")
        print("  3. Run Simple Demo (--simple)")
        print("  4. Run LangChain Demo (--langchain)")
        print("  5. Run AI Agent (--agent)")
        print("  6. Install Dependencies (--install)")
        print("  7. Check Ollama Status (--check)")
        print("\nUsage: python main.py --ui")
        print("=" * 60)

if __name__ == "__main__":
    main()