import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import logging

matplotlib.use('Agg')

logger = logging.getLogger(__name__)


def plot_score_distribution(scores, output_path, title='Prediction Score Distribution'):
    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        n, bins, patches = ax.hist(scores, bins=50, density=True, 
                                   alpha=0.7, color='steelblue', 
                                   edgecolor='black', linewidth=0.5)
        
        from scipy import stats
        density = stats.gaussian_kde(scores)
        xs = np.linspace(scores.min(), scores.max(), 200)
        ax.plot(xs, density(xs), 'r-', linewidth=2, label='Density Curve')
        
        ax.set_xlabel('Prediction Score (Probability)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Density', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=10)
        
        stats_text = f'Mean: {np.mean(scores):.4f}\n'
        stats_text += f'Median: {np.median(scores):.4f}\n'
        stats_text += f'Std: {np.std(scores):.4f}\n'
        stats_text += f'Min: {np.min(scores):.4f}\n'
        stats_text += f'Max: {np.max(scores):.4f}'
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f'Score distribution plot saved to: {output_path}')
        return True
        
    except Exception as e:
        logger.error(f'Error creating score distribution plot: {e}', exc_info=True)
        return False


def plot_score_distribution_simple(scores, output_path, title='Prediction Score Distribution'):
    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        n, bins, patches = ax.hist(scores, bins=50, density=True, 
                                   alpha=0.7, color='steelblue', 
                                   edgecolor='black', linewidth=0.5)
        
        ax.set_xlabel('Prediction Score (Probability)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Density', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        stats_text = f'Mean: {np.mean(scores):.4f}\n'
        stats_text += f'Median: {np.median(scores):.4f}\n'
        stats_text += f'Std: {np.std(scores):.4f}\n'
        stats_text += f'Min: {np.min(scores):.4f}\n'
        stats_text += f'Max: {np.max(scores):.4f}'
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f'Score distribution plot saved to: {output_path}')
        return True
        
    except Exception as e:
        logger.error(f'Error creating score distribution plot: {e}', exc_info=True)
        return False

