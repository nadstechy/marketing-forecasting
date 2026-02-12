#!/bin/bash
# Marketing Forecasting - Quick Start Script
# This script sets up and launches the Marketing Analytics Dashboard

echo "🚀 Marketing Spend Analysis - Quick Start"
echo "=========================================="

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

cd "$(dirname "$0")"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}⚠️  Virtual environment not found. Creating one...${NC}"
    python3 -m venv venv
fi

# Activate virtual environment
echo "📦 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📦 Installing/updating dependencies..."
pip install -q -r requirements.txt

# Create required directories
echo "📁 Creating directories..."
mkdir -p data visualizations

# Check Ollama status
echo -e "\n${YELLOW}Checking Ollama...${NC}"
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo -e "${GREEN}✅ Ollama is running${NC}"
else
    echo -e "${YELLOW}⚠️  Ollama not detected. Please start it with:${NC}"
    echo "   ollama run kimi-k2.5:cloud"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Launch options
echo ""
echo "Select launch option:"
echo "1. Streamlit UI (Interactive Dashboard)"
echo "2. Run CLI Workflow"
echo "3. LangChain Agent Demo"
echo "4. Exit"
echo ""
read -p "Enter choice (1-4): " choice

case $choice in
    1)
        echo -e "${GREEN}🚀 Launching Streamlit UI...${NC}"
        echo "   Access at: http://localhost:8501"
        echo ""
        streamlit run ui/app.py
        ;;
    2)
        echo -e "${GREEN}🚀 Running CLI Workflow...${NC}"
        python main.py --workflow
        ;;
    3)
        echo -e "${GREEN}🤖 Running AI Agent Demo...${NC}"
        python -c "from agents.marketing_agent import run_agent_demo; run_agent_demo()"
        ;;
    4)
        echo "👋 Exiting..."
        exit 0
        ;;
    *)
        echo "Invalid choice. Exiting."
        exit 1
        ;;
esac