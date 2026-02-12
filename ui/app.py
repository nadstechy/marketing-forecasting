"""
Marketing Spend Analysis & Forecasting - Streamlit UI
Interactive dashboard for marketing analytics with visualization
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Add parent directory for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_generator import generate_marketing_spends_data, save_data
from src.forecast_model import MarketingForecastModel
from agents.marketing_agent import MarketingAnalysisAgent

# Page config
st.set_page_config(
    page_title="Marketing Analytics Dashboard",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'model' not in st.session_state:
    st.session_state.model = MarketingForecastModel()
if 'simulated_data' not in st.session_state:
    st.session_state.simulated_data = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if 'coefs' not in st.session_state:
    st.session_state.coefs = None

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/marketing.png", width=80)
    st.title("Navigation")
    
    app_mode = st.radio(
        "Select Mode",
        ["🏠 Home", "📊 Data Generation", "🤖 Model Training", "🔮 Forecast", "📈 Visualization", "🤖 AI Agent"]
    )
    
    st.markdown("---")
    st.subheader("System Status")
    
    if st.session_state.data is not None:
        st.success("✅ Data Loaded")
    else:
        st.warning("⏳ No Data")
    
    if st.session_state.model.is_fitted:
        st.success("✅ Model Trained")
    else:
        st.warning("⏳ Model Not Trained")
    
    if st.session_state.simulated_data is not None:
        st.success("✅ Forecast Ready")
    else:
        st.info("ℹ️ No Forecast")

# Main content
if app_mode == "🏠 Home":
    st.markdown("<h1 class='main-header'>🚀 Marketing Spend Analytics</h1>", unsafe_allow_html=True)
    
    st.markdown("""
    ### Welcome to the Marketing Spend Analysis & Forecasting Platform
    
    This intelligent system helps you:
    
    - **📊 Generate Data**: Create synthetic marketing spend datasets (TV, Digital, Print, Radio)
    - **🤖 Train Models**: Apply linear regression to understand marketing effectiveness
    - **🔮 Forecast**: Simulate future sales using trained coefficients
    - **📈 Visualize**: Create interactive S-curves and Actual vs Forecast charts
    - **🤖 AI Agent**: Use LangChain-powered agents for natural language analysis
    
    ---
    
    ### Quick Start
    
    1. Go to **📊 Data Generation** and create your dataset
    2. Head to **🤖 Model Training** to fit the linear regression
    3. Use **🔮 Forecast** to simulate next 12 months
    4. Explore **📈 Visualization** for interactive charts
    5. Try **🤖 AI Agent** for conversational analysis
    
    ---
    
    ### About Linear Transformation
    
    The model uses the equation: **Sales = β₀ + β₁(TV) + β₂(Digital) + β₃(Print) + β₄(Radio) + ε**
    
    Where coefficients (β) are calculated through Ordinary Least Squares regression.
    """)
    
    # Show quick metrics if data exists
    if st.session_state.data is not None:
        st.subheader("📋 Current Data Summary")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        data = st.session_state.data
        with col1:
            st.metric("Records", len(data))
        with col2:
            st.metric("Avg TV Spend", f"${data['tv_spends'].mean():,.1f}k")
        with col3:
            st.metric("Avg Digital", f"${data['digital_spends'].mean():,.1f}k")
        with col4:
            st.metric("Avg Sales", f"${data['target_sales'].mean():,.1f}k")
        with col5:
            total_spend = data[['tv_spends', 'digital_spends', 'print_spends', 'radio_spends']].mean().sum()
            st.metric("Total Avg Spend", f"${total_spend:,.1f}k")

elif app_mode == "📊 Data Generation":
    st.header("📊 Data Generation")
    st.markdown("Generate synthetic marketing spend data with realistic correlations")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        n_months = st.slider("Number of months", 12, 60, 24, step=6)
        
        if st.button("🎲 Generate Data", type="primary", use_container_width=True):
            with st.spinner("Generating marketing data..."):
                st.session_state.data = generate_marketing_spends_data(n_months)
                filepath = save_data(st.session_state.data, f"marketing_spends_{n_months}m.csv")
            
            st.success(f"✅ Generated {len(st.session_state.data)} months of data!")
            
            # Display sample
            st.subheader("Sample Data")
            st.dataframe(st.session_state.data.head(10), use_container_width=True)
            
            # Statistics
            st.subheader("Statistical Summary")
            st.dataframe(st.session_state.data.describe(), use_container_width=True)
    
    with col2:
        st.info("""
        **Generated Fields:**
        - `date`: Monthly timestamps
        - `tv_spends`: TV advertising (k$)
        - `digital_spends`: Digital marketing (k$)
        - `print_spends`: Print media (k$)
        - `radio_spends`: Radio campaigns (k$)
        - `target_sales`: Resulting sales (k$)
        
        Sales are correlated with marketing spends using realistic ROI ratios.
        """)

elif app_mode == "🤖 Model Training":
    st.header("🤖 Model Training")
    st.markdown("Train a Linear Regression model to understand marketing effectiveness")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please generate data first in the Data Generation section")
    else:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            if st.button("🏋️ Train Model", type="primary", use_container_width=True):
                with st.spinner("Training model..."):
                    metrics = st.session_state.model.fit(st.session_state.data)
                    st.session_state.predictions = st.session_state.model.predict(st.session_state.data)
                    st.session_state.coefs = metrics['coefficients']
                
                st.success("✅ Model trained successfully!")
                
                # Display metrics
                st.metric("Training R²", f"{metrics['train_r2']:.4f}")
                st.metric("Testing R²", f"{metrics['test_r2']:.4f}")
                st.metric("Intercept", f"{metrics['intercept']:.4f}")
        
        with col2:
            if st.session_state.model.is_fitted:
                st.subheader("📊 Model Coefficients")
                st.markdown("Impact of each $1k spent on sales:")
                
                coefs = st.session_state.coefs
                coef_df = pd.DataFrame({
                    'Channel': ['TV', 'Digital', 'Print', 'Radio'],
                    'Coefficient': [coefs['tv_spends'], coefs['digital_spends'], 
                                   coefs['print_spends'], coefs['radio_spends']],
                    'ROI_Pct': [coefs['tv_spends']*100, coefs['digital_spends']*100,
                               coefs['print_spends']*100, coefs['radio_spends']*100]
                })
                
                # Color based on coefficient value
                coef_df['Color'] = coef_df['Coefficient'].apply(
                    lambda x: '🟢' if x > 1 else ('🟡' if x > 0.5 else '🔴')
                )
                
                st.dataframe(coef_df, use_container_width=True, hide_index=True)
                
                # Coefficient chart
                fig = px.bar(
                    coef_df, 
                    x='Channel', 
                    y='Coefficient',
                    color='Coefficient',
                    color_continuous_scale='RdYlGn',
                    title='Marketing Channel Effectiveness'
                )
                st.plotly_chart(fig, use_container_width=True)

elif app_mode == "🔮 Forecast":
    st.header("🔮 Sales Forecast Simulation")
    st.markdown("Simulate future sales using the trained regression coefficients")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please generate data first")
    elif not st.session_state.model.is_fitted:
        st.warning("⚠️ Please train the model first")
    else:
        col1, col2 = st.columns([1, 3])
        
        with col1:
            n_forecast = st.slider("Forecast months", 6, 24, 12)
            
            if st.button("🔮 Run Forecast", type="primary", use_container_width=True):
                with st.spinner("Simulating future months..."):
                    st.session_state.simulated_data = st.session_state.model.simulate_next_months(
                        st.session_state.data, n_forecast
                    )
                
                st.success(f"✅ Simulated {n_forecast} months!")
                
                # Show summary
                avg_historical = st.session_state.data['target_sales'].mean()
                avg_forecast = st.session_state.simulated_data['target_sales'].mean()
                
                st.metric("Historical Avg", f"${avg_historical:,.1f}k")
                st.metric("Forecast Avg", f"${avg_forecast:,.1f}k")
                st.metric("Change", f"{((avg_forecast/avg_historical)-1)*100:+.1f}%")
        
        with col2:
            if st.session_state.simulated_data is not None:
                st.subheader("📋 Forecast Data Preview")
                st.dataframe(st.session_state.simulated_data.head(10), use_container_width=True)
                
                # Download button
                csv = st.session_state.simulated_data.to_csv(index=False)
                st.download_button(
                    label="📥 Download Forecast CSV",
                    data=csv,
                    file_name=f"forecast_{n_forecast}months.csv",
                    mime="text/csv"
                )

elif app_mode == "📈 Visualization":
    st.header("📈 Data Visualization")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please generate data first")
    else:
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Actual vs Predicted", 
            "🥧 Spend Distribution",
            "📈 Sales Forecast",
            "📉 S-Curve Analysis"
        ])
        
        with tab1:
            st.subheader("Actual vs Predicted Sales")
            
            if st.session_state.predictions is not None:
                plot_df = st.session_state.data.copy()
                plot_df['Predicted'] = st.session_state.predictions
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=plot_df['date'], y=plot_df['target_sales'],
                    mode='lines+markers', name='Actual Sales',
                    line=dict(color='#1E88E5', width=2)
                ))
                fig.add_trace(go.Scatter(
                    x=plot_df['date'], y=plot_df['Predicted'],
                    mode='lines+markers', name='Predicted Sales',
                    line=dict(color='#E53935', width=2, dash='dash')
                ))
                fig.update_layout(
                    title='Model Performance: Actual vs Predicted',
                    xaxis_title='Date',
                    yaxis_title='Sales (k$)',
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Residual plot
                residuals = plot_df['target_sales'] - plot_df['Predicted']
                fig2 = px.scatter(
                    x=plot_df['Predicted'], y=residuals,
                    title='Residual Plot',
                    labels={'x': 'Predicted Values', 'y': 'Residuals'}
                )
                fig2.add_hline(y=0, line_dash="dash", line_color="red")
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("Train the model to see predictions vs actuals")
        
        with tab2:
            st.subheader("Marketing Spend Distribution")
            
            spends_df = pd.DataFrame({
                'Channel': ['TV', 'Digital', 'Print', 'Radio'],
                'Average Spend': [
                    st.session_state.data['tv_spends'].mean(),
                    st.session_state.data['digital_spends'].mean(),
                    st.session_state.data['print_spends'].mean(),
                    st.session_state.data['radio_spends'].mean()
                ]
            })
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.pie(spends_df, values='Average Spend', names='Channel',
                           title='Budget Allocation by Channel',
                           color_discrete_sequence=px.colors.qualitative.Set3)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.bar(spends_df, x='Channel', y='Average Spend',
                           title='Average Monthly Spends',
                           color='Channel')
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("Sales Forecast Visualization")
            
            if st.session_state.simulated_data is not None:
                # Combine data
                historical = st.session_state.data[['date', 'target_sales']].copy()
                historical['Type'] = 'Historical'
                
                forecast = st.session_state.simulated_data[['date', 'target_sales']].copy()
                forecast['Type'] = 'Forecast'
                
                combined = pd.concat([historical, forecast], ignore_index=True)
                
                fig = px.line(
                    combined, x='date', y='target_sales', color='Type',
                    title='Sales Forecast: Historical vs Projected',
                    labels={'target_sales': 'Sales (k$)', 'date': 'Date'},
                    color_discrete_map={'Historical': '#1E88E5', 'Forecast': '#43A047'}
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Show confidence interval simulation
                st.subheader("Forecast with Confidence Bands")
                
                forecast_values = st.session_state.simulated_data['target_sales']
                std_dev = forecast_values.std()
                
                fig_ci = go.Figure()
                fig_ci.add_trace(go.Scatter(
                    x=st.session_state.simulated_data['date'],
                    y=forecast_values + 1.96*std_dev,
                    mode='lines', line=dict(width=0), showlegend=False
                ))
                fig_ci.add_trace(go.Scatter(
                    x=st.session_state.simulated_data['date'],
                    y=forecast_values - 1.96*std_dev,
                    mode='lines', line=dict(width=0), fill='tonexty',
                    fillcolor='rgba(67, 160, 71, 0.2)', name='95% Confidence'
                ))
                fig_ci.add_trace(go.Scatter(
                    x=st.session_state.simulated_data['date'],
                    y=forecast_values,
                    mode='lines+markers', name='Forecast',
                    line=dict(color='#43A047', width=2)
                ))
                fig_ci.update_layout(title='Forecast with Confidence Interval')
                st.plotly_chart(fig_ci, use_container_width=True)
            else:
                st.info("Run a forecast simulation to see projections")
        
        with tab4:
            st.subheader("S-Curve Analysis")
            st.markdown("Cumulative sales showing growth patterns over time")
            
            if st.session_state.predictions is not None:
                cumulative_actual = st.session_state.data['target_sales'].cumsum()
                cumulative_pred = pd.Series(st.session_state.predictions).cumsum()
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=cumulative_actual, mode='lines', name='Cumulative Actual',
                    line=dict(color='#1E88E5', width=3)
                ))
                fig.add_trace(go.Scatter(
                    y=cumulative_pred, mode='lines', name='Cumulative Predicted',
                    line=dict(color='#E53935', width=3, dash='dot')
                ))
                fig.update_layout(
                    title='S-Curve: Cumulative Sales Growth',
                    xaxis_title='Time Period',
                    yaxis_title='Cumulative Sales (k$)',
                    hovermode='x'
                )
                st.plotly_chart(fig, use_container_width=True)
                
                if st.session_state.simulated_data is not None:
                    cumulative_forecast = st.session_state.simulated_data['target_sales'].cumsum()
                    
                    # Extended S-curve
                    fig2 = go.Figure()
                    fig2.add_trace(go.Scatter(
                        y=cumulative_actual, mode='lines', name='Historical',
                        line=dict(color='#1E88E5', width=2)
                    ))
                    fig2.add_trace(go.Scatter(
                        x=list(range(len(cumulative_actual), 
                                   len(cumulative_actual) + len(cumulative_forecast))),
                        y=cumulative_forecast + cumulative_actual.iloc[-1],
                        mode='lines', name='Forecast',
                        line=dict(color='#43A047', width=2)
                    ))
                    fig2.add_vline(x=len(cumulative_actual), line_dash="dash", line_color="gray")
                    fig2.update_layout(title='Extended S-Curve with Forecast')
                    st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("Train the model to see S-curve analysis")

elif app_mode == "🤖 AI Agent":
    st.header("🤖 LangChain AI Agent")
    st.markdown("Interact with the marketing analysis system using natural language")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if not hasattr(st.session_state, 'agent'):
            st.session_state.agent = MarketingAnalysisAgent()
        
        user_input = st.text_area(
            "💬 Ask me about marketing analysis:",
            placeholder="Try: 'Generate 24 months of data', 'Train the model', 'Analyze marketing ROI'",
            height=80
        )
        
        if st.button("🚀 Send", type="primary"):
            if user_input:
                with st.spinner("🤖 Processing..."):
                    try:
                        result = st.session_state.agent.run(user_input)
                        
                        # Add to chat history
                        if 'chat_history' not in st.session_state:
                            st.session_state.chat_history = []
                        st.session_state.chat_history.append((user_input, result))
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        
        # Display chat history
        if 'chat_history' in st.session_state:
            st.subheader("💬 Conversation")
            for user_msg, agent_msg in reversed(st.session_state.chat_history):
                with st.container():
                    st.markdown(f"**👤 You:** {user_msg}")
                    st.markdown(f"**🤖 Agent:** {agent_msg}")
                    st.divider()
    
    with col2:
        st.info("""
        **Example Commands:**
        
        • Generate 24 months of data
        • Train the linear regression model
        • Make predictions
        • Forecast next 12 months
        • Get insights on marketing ROI
        • Which channel has highest ROI?
        
        The agent will execute the appropriate tools automatically.
        """)
        
        if st.button("▶️ Run Demo Workflow"):
            with st.spinner("Running automated demo..."):
                import threading
                
                demo_steps = [
                    "Generate 24 months of marketing data",
                    "Train the regression model",
                    "Analyze marketing ROI",
                    "Forecast next 12 months"
                ]
                
                results = []
                for step in demo_steps:
                    try:
                        result = st.session_state.agent.run(step)
                        results.append((step, result))
                    except Exception as e:
                        results.append((step, f"Error: {e}"))
                
                st.session_state.demo_results = results
        
        if 'demo_results' in st.session_state:
            st.subheader("📋 Demo Results")
            for step, result in st.session_state.demo_results:
                with st.expander(f"✓ {step}"):
                    st.text(result)

# Footer
st.markdown("---")
st.markdown("<center>🚀 Marketing Analytics Platform | Powered by LangChain + Ollama + Streamlit</center>", unsafe_allow_html=True)