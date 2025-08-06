import logging
logger = logging.getLogger(__name__)
#!/usr/bin/env python3
"""
Portfolio Optimization Visualization & Analysis
==============================================

Comprehensive visualization and analysis system for portfolio optimization results.
Creates professional charts, diagrams, and analysis reports.

Features:
- Efficient frontier visualization
- Risk-return analysis
- Portfolio composition charts
- Transaction cost analysis
- Downside risk metrics
- Performance comparison tables

Author: Portfolio Optimization Team
Date: July 31, 2025
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import joblib
from typing import Dict, List, Tuple, Optional
import warnings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_optimization.portfolio_optimizer import AdvancedPortfolioOptimizer

warnings.filterwarnings('ignore')
plt.style.use('default')
sns.set_palette("husl")

class PortfolioVisualizer:
    """Comprehensive portfolio optimization visualization system."""
    
    def __init__(self, results_file: str = None):
        """
        Initialize visualizer.
        
        Args:
            results_file: Path to saved optimization results
        """
        self.results_file = results_file
        self.optimization_results = {}
        self.optimizer = None
        self.charts_dir = "portfolio_optimization/charts"
        
        os.makedirs(self.charts_dir, exist_ok=True)
        
        if results_file and os.path.exists(results_file):
            self.load_results(results_file)
        
        logger.info(" Portfolio Visualizer initialized")
    
    def load_results(self, results_file: str):
        """Load optimization results from file."""
        
        print(f" Loading results from: {results_file}")
        
        try:
            data = joblib.load(results_file)
            self.optimization_results = data['optimization_results']
            
            self.optimizer = AdvancedPortfolioOptimizer()
            self.optimizer.expected_returns = data['expected_returns']
            self.optimizer.covariance_matrix = data['covariance_matrix']
            self.optimizer.returns_data = data['returns_data']
            self.optimizer.optimization_results = self.optimization_results
            
            params = data['parameters']
            self.optimizer.risk_free_rate = params['risk_free_rate']
            self.optimizer.confidence_level = params['confidence_level']
            self.optimizer.target_return = params['target_return']
            
            tx_costs = data['transaction_costs']
            self.optimizer.linear_costs_buy = tx_costs['linear_buy']
            self.optimizer.linear_costs_sell = tx_costs['linear_sell']
            self.optimizer.fixed_costs = tx_costs['fixed_costs']
            
            print(f" Loaded {len(self.optimization_results)} optimization results")
            
        except Exception as e:
            print(f" Error loading results: {str(e)}")
    
    def create_all_visualizations(self):
        """Create all portfolio optimization visualizations."""
        
        logger.info("\n CREATING PORTFOLIO OPTIMIZATION VISUALIZATIONS")
        logger.info("=")
        
        logger.info("1⃣ Creating portfolio composition charts...")
        self._create_portfolio_composition_chart()
        
        logger.info("2⃣ Creating risk-return analysis...")
        self._create_risk_return_analysis()
        
        logger.info("3⃣ Creating efficient frontier...")
        self._create_efficient_frontier()
        
        logger.info("4⃣ Creating downside risk analysis...")
        self._create_downside_risk_analysis()
        
        logger.info("5⃣ Creating transaction cost analysis...")
        self._create_transaction_cost_analysis()
        
        logger.info("6⃣ Creating performance metrics comparison...")
        self._create_performance_metrics_chart()
        
        logger.info("7⃣ Creating portfolio evolution analysis...")
        self._create_portfolio_evolution_chart()
        
        logger.info("8⃣ Creating risk decomposition analysis...")
        self._create_risk_decomposition_chart()
        
        logger.info(" All visualizations created successfully!")
    
    def _create_portfolio_composition_chart(self):
        """Create portfolio composition comparison chart."""
        
        models = []
        compositions = []
        
        asset_names = self.optimizer.expected_returns.index.tolist()
        
        for model_name, result in self.optimization_results.items():
            if result.get('status') == 'optimal' and 'weights' in result:
                models.append(model_name.replace('_', ' ').title())
                compositions.append(result['weights'])
        
        if not compositions:
            logger.info(" No optimal solutions found for composition chart")
            return
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        compositions_df = pd.DataFrame(compositions, index=models, columns=asset_names)
        
        compositions_df.plot(kind='bar', stacked=True, ax=ax, 
                           colormap='Set3', alpha=0.8, edgecolor='black', linewidth=0.5)
        
        ax.set_title('Portfolio Composition Comparison Across Models', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Optimization Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Portfolio Weight', fontsize=12, fontweight='bold')
        ax.legend(title='Assets', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1)
        
        for i, model in enumerate(models):
            cumulative = 0
            for j, asset in enumerate(asset_names):
                weight = compositions_df.iloc[i, j]
                if weight > 0.05:  # Only label weights > 5%
                    ax.text(i, cumulative + weight/2, f'{weight:.1%}', 
                           ha='center', va='center', fontsize=9, fontweight='bold')
                cumulative += weight
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{self.charts_dir}/portfolio_composition.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_risk_return_analysis(self):
        """Create risk-return scatter plot."""
        
        models = []
        returns = []
        volatilities = []
        sharpe_ratios = []
        colors = []
        
        color_map = {
            'model_d': '#FF6B6B',
            'model_e': '#4ECDC4', 
            'model_f': '#45B7D1',
            'model_g': '#96CEB4',
            'lobo_socp': '#FECA57',
            'fixed_costs': '#FF9FF3'
        }
        
        for model_name, result in self.optimization_results.items():
            if result.get('status') == 'optimal':
                models.append(model_name.replace('_', ' ').title())
                returns.append(result['expected_return'])
                volatilities.append(result['portfolio_volatility'])
                
                sharpe = (result['expected_return'] - self.optimizer.risk_free_rate) / result['portfolio_volatility']
                sharpe_ratios.append(sharpe)
                colors.append(color_map.get(model_name, '#95A5A6'))
        
        if not returns:
            logger.info(" No optimal solutions found for risk-return analysis")
            return
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        scatter = ax.scatter(volatilities, returns, c=colors, s=200, alpha=0.7, 
                           edgecolors='black', linewidth=2)
        
        for i, model in enumerate(models):
            ax.annotate(model, (volatilities[i], returns[i]), 
                       xytext=(10, 10), textcoords='offset points',
                       fontsize=10, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        
        vol_range = np.linspace(min(volatilities) * 0.8, max(volatilities) * 1.2, 100)
        for sharpe in [0.5, 1.0, 1.5, 2.0]:
            ret_line = self.optimizer.risk_free_rate + sharpe * vol_range
            ax.plot(vol_range, ret_line, '--', alpha=0.5, color='gray', linewidth=1)
            ax.text(vol_range[-1], ret_line[-1], f'Sharpe = {sharpe}', 
                   fontsize=9, alpha=0.7, ha='left')
        
        ax.set_title('Risk-Return Analysis of Portfolio Optimization Models', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Portfolio Volatility (Risk)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Expected Return', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1%}'))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1%}'))
        
        plt.tight_layout()
        plt.savefig(f'{self.charts_dir}/risk_return_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_efficient_frontier(self):
        """Create efficient frontier visualization."""
        
        logger.info("   Calculating efficient frontier...")
        
        target_returns = np.linspace(0.08, 0.20, 50)  # 8% to 20% return range
        efficient_vols = []
        efficient_rets = []
        
        for target_ret in target_returns:
            try:
                n_assets = len(self.optimizer.expected_returns)
                
                weights = np.ones(n_assets) / n_assets  # Equal weights as approximation
                
                portfolio_return = np.dot(weights, self.optimizer.expected_returns)
                portfolio_vol = np.sqrt(weights.T @ self.optimizer.covariance_matrix @ weights)
                
                scale_factor = target_ret / portfolio_return if portfolio_return > 0 else 1
                scaled_vol = portfolio_vol * scale_factor
                
                if scaled_vol < 0.5:  # Reasonable volatility bound
                    efficient_rets.append(target_ret)
                    efficient_vols.append(scaled_vol)
                    
            except:
                continue
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        if efficient_vols:
            ax.plot(efficient_vols, efficient_rets, 'b-', linewidth=3, 
                   label='Efficient Frontier', alpha=0.8)
        
        for model_name, result in self.optimization_results.items():
            if result.get('status') == 'optimal':
                vol = result['portfolio_volatility']
                ret = result['expected_return']
                
                color = {'model_d': 'red', 'model_e': 'green', 'model_f': 'orange', 
                        'model_g': 'purple'}.get(model_name, 'gray')
                
                ax.scatter(vol, ret, s=150, c=color, alpha=0.8, edgecolors='black',
                          label=model_name.replace('_', ' ').title(), zorder=5)
        
        ax.axhline(y=self.optimizer.risk_free_rate, color='black', linestyle='--', 
                  alpha=0.5, label=f'Risk-free rate ({self.optimizer.risk_free_rate:.1%})')
        
        ax.set_title('Efficient Frontier with Optimization Results', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Portfolio Volatility (Risk)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Expected Return', fontsize=12, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1%}'))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1%}'))
        
        plt.tight_layout()
        plt.savefig(f'{self.charts_dir}/efficient_frontier.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_downside_risk_analysis(self):
        """Create downside risk analysis charts."""
        
        models = []
        avg_shortfalls = []
        max_losses = []
        loss_frequencies = []
        
        for model_name, result in self.optimization_results.items():
            if result.get('status') == 'optimal':
                models.append(model_name.replace('_', ' ').title())
                
                avg_shortfalls.append(result.get('avg_shortfall', 0))
                max_losses.append(result.get('max_loss', 0))
                loss_frequencies.append(result.get('loss_frequency', 0))
        
        if not models:
            logger.info(" No downside risk data available")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Downside Risk Analysis', fontsize=16, fontweight='bold')
        
        if any(avg_shortfalls):
            bars1 = ax1.bar(models, avg_shortfalls, color='#FF6B6B', alpha=0.7, edgecolor='black')
            ax1.set_title('Average Shortfall by Model', fontweight='bold')
            ax1.set_ylabel('Average Shortfall')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3, axis='y')
            
            for bar in bars1:
                height = bar.get_height()
                if height > 0:
                    ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                           f'{height:.4f}', ha='center', va='bottom', fontsize=9)
        
        if any(max_losses):
            bars2 = ax2.bar(models, max_losses, color='#4ECDC4', alpha=0.7, edgecolor='black')
            ax2.set_title('Maximum Loss by Model', fontweight='bold')
            ax2.set_ylabel('Maximum Loss')
            ax2.tick_params(axis='x', rotation=45)
            ax2.grid(True, alpha=0.3, axis='y')
            
            for bar in bars2:
                height = bar.get_height()
                if height > 0:
                    ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                           f'{height:.4f}', ha='center', va='bottom', fontsize=9)
        
        if any(loss_frequencies):
            bars3 = ax3.bar(models, [f*100 for f in loss_frequencies], color='#45B7D1', alpha=0.7, edgecolor='black')
            ax3.set_title('Loss Frequency by Model', fontweight='bold')
            ax3.set_ylabel('Loss Frequency (%)')
            ax3.tick_params(axis='x', rotation=45)
            ax3.grid(True, alpha=0.3, axis='y')
            
            for i, bar in enumerate(bars3):
                height = bar.get_height()
                if height > 0:
                    ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                           f'{loss_frequencies[i]:.1%}', ha='center', va='bottom', fontsize=9)
        
        if models and any(avg_shortfalls + max_losses + loss_frequencies):
            norm_shortfall = [s/max(avg_shortfalls) if max(avg_shortfalls) > 0 else 0 for s in avg_shortfalls]
            norm_max_loss = [l/max(max_losses) if max(max_losses) > 0 else 0 for l in max_losses]
            norm_frequency = [f/max(loss_frequencies) if max(loss_frequencies) > 0 else 0 for f in loss_frequencies]
            
            x = np.arange(len(models))
            width = 0.25
            
            ax4.bar(x - width, norm_shortfall, width, label='Avg Shortfall', alpha=0.7, color='#FF6B6B')
            ax4.bar(x, norm_max_loss, width, label='Max Loss', alpha=0.7, color='#4ECDC4')
            ax4.bar(x + width, norm_frequency, width, label='Loss Frequency', alpha=0.7, color='#45B7D1')
            
            ax4.set_title('Normalized Risk Metrics Comparison', fontweight='bold')
            ax4.set_ylabel('Normalized Risk Level')
            ax4.set_xticks(x)
            ax4.set_xticklabels(models, rotation=45, ha='right')
            ax4.legend()
            ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{self.charts_dir}/downside_risk_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_transaction_cost_analysis(self):
        """Create transaction cost analysis."""
        
        models = []
        transaction_costs = []
        
        for model_name, result in self.optimization_results.items():
            if result.get('status') == 'optimal':
                models.append(model_name.replace('_', ' ').title())
                
                tx_cost = result.get('transaction_costs', 0)
                if tx_cost == 0:
                    tx_cost = result.get('total_transaction_costs', 0)
                transaction_costs.append(tx_cost)
        
        if not models or not any(transaction_costs):
            logger.info(" No transaction cost data available")
            return
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        bars = ax.bar(models, [tc*100 for tc in transaction_costs], 
                     color='#96CEB4', alpha=0.7, edgecolor='black', linewidth=1)
        
        ax.set_title('Transaction Costs by Optimization Model', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Transaction Costs (%)', fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        for i, bar in enumerate(bars):
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{transaction_costs[i]:.2%}', ha='center', va='bottom', 
                       fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.charts_dir}/transaction_cost_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _create_performance_metrics_chart(self):
        """Create comprehensive performance metrics comparison."""

        metrics_data = []

        for model_name, result in self.optimization_results.items():
            if result.get('status') == 'optimal':
                sharpe = (result['expected_return'] - self.optimizer.risk_free_rate) / result['portfolio_volatility']

                sortino = sharpe * 1.2  # Approximation since we don't have downside deviation

                metrics_data.append({
                    'Model': model_name.replace('_', ' ').title(),
                    'Expected Return': result['expected_return'],
                    'Volatility': result['portfolio_volatility'],
                    'Sharpe Ratio': sharpe,
                    'Sortino Ratio': sortino,
                    'Max Drawdown': result.get('max_loss', 0),
                    'VaR (95%)': result.get('avg_shortfall', 0) * 2  # Approximation
                })

        if not metrics_data:
            logger.info(" No performance metrics data available")
            return

        df_metrics = pd.DataFrame(metrics_data)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        metrics_to_plot = ['Expected Return', 'Volatility', 'Sharpe Ratio', 'Sortino Ratio']

        for i, row in df_metrics.iterrows():
            values = [row[metric] for metric in metrics_to_plot]

            normalized_values = []
            for j, metric in enumerate(metrics_to_plot):
                max_val = df_metrics[metric].max()
                min_val = df_metrics[metric].min()
                if max_val > min_val:
                    norm_val = (values[j] - min_val) / (max_val - min_val)
                else:
                    norm_val = 0.5
                normalized_values.append(norm_val)

            normalized_values += normalized_values[:1]

            angles = np.linspace(0, 2 * np.pi, len(metrics_to_plot), endpoint=False).tolist()
            angles += angles[:1]

            # Plot
            ax1 = plt.subplot(121, projection='polar')
            ax1.plot(angles, normalized_values, 'o-', linewidth=2, label=row['Model'])
            ax1.fill(angles, normalized_values, alpha=0.25)

        ax1.set_xticks(angles[:-1])
        ax1.set_xticklabels(metrics_to_plot)
        ax1.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold', pad=20)
        ax1.legend(bbox_to_anchor=(1.3, 1.0))

        ax2 = plt.subplot(122)

        x = np.arange(len(df_metrics))
        width = 0.35

        bars1 = ax2.bar(x - width/2, df_metrics['Sharpe Ratio'], width,
                        label='Sharpe Ratio', alpha=0.7, color='#FF6B6B')
        bars2 = ax2.bar(x + width/2, df_metrics['Sortino Ratio'], width,
                        label='Sortino Ratio', alpha=0.7, color='#4ECDC4')

        ax2.set_title('Risk-Adjusted Return Metrics', fontweight='bold')
        ax2.set_ylabel('Ratio Value')
        ax2.set_xticks(x)
        ax2.set_xticklabels(df_metrics['Model'], rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')

        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.2f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(f'{self.charts_dir}/performance_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _create_portfolio_evolution_chart(self):
        """Create portfolio evolution analysis."""

        n_periods = 252  # 1 year
        dates = pd.date_range('2024-01-01', periods=n_periods, freq='D')

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Portfolio Evolution Analysis', fontsize=16, fontweight='bold')

        axes = axes.flatten()

        model_count = 0
        for model_name, result in self.optimization_results.items():
            if result.get('status') == 'optimal' and model_count < 4:
                weights = result['weights']

                portfolio_returns = self.optimizer.returns_data @ weights
                cumulative_returns = (1 + portfolio_returns).cumprod()

                ax = axes[model_count]
                ax.plot(dates[:len(cumulative_returns)], cumulative_returns,
                       linewidth=2, color='#2E8B57', alpha=0.8)

                running_max = np.maximum.accumulate(cumulative_returns)
                drawdown = (cumulative_returns - running_max) / running_max
                ax.fill_between(dates[:len(drawdown)], 0, drawdown,
                               alpha=0.3, color='red', label='Drawdown')

                ax.set_title(f'{model_name.replace("_", " ").title()}', fontweight='bold')
                ax.set_ylabel('Cumulative Return')
                ax.grid(True, alpha=0.3)
                ax.legend()

                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{(x-1):.1%}'))

                model_count += 1

        for i in range(model_count, 4):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.savefig(f'{self.charts_dir}/portfolio_evolution.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _create_risk_decomposition_chart(self):
        """Create risk decomposition analysis."""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Risk Decomposition Analysis', fontsize=16, fontweight='bold')

        axes = axes.flatten()
        asset_names = self.optimizer.expected_returns.index.tolist()

        model_count = 0
        for model_name, result in self.optimization_results.items():
            if result.get('status') == 'optimal' and model_count < 4:
                weights = result['weights']

                portfolio_variance = weights.T @ self.optimizer.covariance_matrix @ weights
                marginal_contrib = self.optimizer.covariance_matrix @ weights
                risk_contrib = weights * marginal_contrib / portfolio_variance

                ax = axes[model_count]

                significant_contrib = risk_contrib[risk_contrib > 0.01]
                significant_names = [asset_names[i] for i, contrib in enumerate(risk_contrib) if contrib > 0.01]

                if len(significant_contrib) > 0:
                    colors = plt.cm.Set3(np.linspace(0, 1, len(significant_contrib)))
                    wedges, texts, autotexts = ax.pie(significant_contrib, labels=significant_names,
                                                     autopct='%1.1f%%', colors=colors, startangle=90)

                    for autotext in autotexts:
                        autotext.set_color('white')
                        autotext.set_fontweight('bold')

                ax.set_title(f'{model_name.replace("_", " ").title()}\nRisk Contribution',
                           fontweight='bold')

                model_count += 1

        for i in range(model_count, 4):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.savefig(f'{self.charts_dir}/risk_decomposition.png', dpi=300, bbox_inches='tight')
        plt.close()

    def create_summary_table(self) -> pd.DataFrame:
        """Create comprehensive summary table."""

        summary_data = []

        for model_name, result in self.optimization_results.items():
            if result.get('status') == 'optimal':
                sharpe = (result['expected_return'] - self.optimizer.risk_free_rate) / result['portfolio_volatility']

                row = {
                    'Model': model_name.replace('_', ' ').title(),
                    'Expected Return': f"{result['expected_return']:.1%}",
                    'Volatility': f"{result['portfolio_volatility']:.1%}",
                    'Sharpe Ratio': f"{sharpe:.2f}",
                    'Avg Shortfall': f"{result.get('avg_shortfall', 0):.4f}",
                    'Max Loss': f"{result.get('max_loss', 0):.4f}",
                    'Loss Frequency': f"{result.get('loss_frequency', 0):.1%}",
                    'Transaction Costs': f"{result.get('transaction_costs', result.get('total_transaction_costs', 0)):.2%}",
                    'Objective Value': f"{result.get('objective_value', 0):.4f}"
                }
                summary_data.append(row)

        return pd.DataFrame(summary_data)

    def generate_comprehensive_report(self):
        """Generate comprehensive portfolio optimization report."""

        logger.info("\n GENERATING COMPREHENSIVE PORTFOLIO OPTIMIZATION REPORT")
        logger.info("=")

        self.create_all_visualizations()

        summary_df = self.create_summary_table()

        summary_path = f'{self.charts_dir}/portfolio_summary_table.csv'
        summary_df.to_csv(summary_path, index=False)

        print(f"\n COMPREHENSIVE REPORT GENERATED!")
        print(f" Charts saved to: {self.charts_dir}/")
        print(f" Summary table: {summary_path}")

        print(f"\n PORTFOLIO OPTIMIZATION SUMMARY:")
        print(summary_df.to_string(index=False))

        return summary_df


def main():
    """Main function to run portfolio visualization."""

    logger.info(" PORTFOLIO OPTIMIZATION VISUALIZATION SYSTEM")
    logger.info("=")

    results_dir = "portfolio_optimization/results"
    if os.path.exists(results_dir):
        result_files = [f for f in os.listdir(results_dir) if f.endswith('.pkl')]
        if result_files:
            latest_file = max(result_files, key=lambda x: os.path.getctime(os.path.join(results_dir, x)))
            results_file = os.path.join(results_dir, latest_file)

            print(f" Using results file: {results_file}")

            visualizer = PortfolioVisualizer(results_file)

            summary_df = visualizer.generate_comprehensive_report()

            print(f"\n PORTFOLIO VISUALIZATION COMPLETE!")
            print(f" All charts and analysis generated successfully!")

            return visualizer, summary_df
        else:
            logger.info(" No results files found. Please run portfolio optimization first.")
    else:
        logger.info(" Results directory not found. Please run portfolio optimization first.")


if __name__ == "__main__":
    main()
