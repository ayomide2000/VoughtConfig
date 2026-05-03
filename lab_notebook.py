"""
Lab Notebook: VoughtConfig Usage Examples
Practical demonstrations of managing ML ensemble configurations like a lab scientist.
"""

from vought_config import (
    VoughtConfig, get_config, print_default_constants,
    CatBoostConfig, LGBMConfig, RidgeConfig, EnsembleConfig,
    ModelType
)


# ============================================================================
# EXAMPLE 1: Basic Usage - Get Default Configurations
# ============================================================================

def example_1_basic_defaults():
    """Retrieve default configurations for each model."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Default Configurations")
    print("="*70)
    
    config = VoughtConfig.get_instance()
    
    print("\n🎯 CatBoost Config:")
    cb_config = config.get_catboost_config()
    for key, value in cb_config.items():
        print(f"   {key}: {value}")
    
    print("\n🎯 LGBM Config:")
    lgbm_config = config.get_lgbm_config()
    for key, value in lgbm_config.items():
        print(f"   {key}: {value}")
    
    print("\n🎯 Ridge Config:")
    ridge_config = config.get_ridge_config()
    for key, value in ridge_config.items():
        print(f"   {key}: {value}")


# ============================================================================
# EXAMPLE 2: Custom Experiment - Hyperparameter Tuning
# ============================================================================

def example_2_custom_experiment():
    """Initialize a custom experiment with tuned hyperparameters."""
    print("\n" + "="*70)
    print("EXAMPLE 2: Custom Experiment - Hyperparameter Tuning")
    print("="*70)
    
    # Experiment A: More aggressive learning
    config_aggressive = VoughtConfig.initialize(
        catboost_learning_rate=0.15,
        catboost_iterations=300,
        lgbm_learning_rate=0.15,
        lgbm_num_leaves=63,
        ridge_alpha=0.1,
    )
    
    print("\n🧪 Experiment A: Aggressive Learning")
    print(f"   CatBoost LR: {config_aggressive.get_catboost_config()['learning_rate']}")
    print(f"   LGBM LR:     {config_aggressive.get_lgbm_config()['learning_rate']}")
    print(f"   Ridge Alpha: {config_aggressive.get_ridge_config()['alpha']}")
    
    # Experiment B: Conservative with regularization
    config_conservative = VoughtConfig.initialize(
        catboost_learning_rate=0.01,
        catboost_l2_leaf_reg=5.0,
        catboost_iterations=1000,
        lgbm_learning_rate=0.01,
        lgbm_feature_fraction=0.5,
        ridge_alpha=10.0,
    )
    
    print("\n🧪 Experiment B: Conservative with Regularization")
    print(f"   CatBoost LR: {config_conservative.get_catboost_config()['learning_rate']}")
    print(f"   LGBM LR:     {config_conservative.get_lgbm_config()['learning_rate']}")
    print(f"   Ridge Alpha: {config_conservative.get_ridge_config()['alpha']}")


# ============================================================================
# EXAMPLE 3: Validation - Preventing Invalid Configurations
# ============================================================================

def example_3_validation():
    """Demonstrate configuration validation to catch mistakes early."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Configuration Validation")
    print("="*70)
    
    # Valid configuration
    try:
        valid_config = CatBoostConfig(
            learning_rate=0.05,
            depth=6,
            iterations=500
        )
        valid_config.validate()
        print("✓ Valid CatBoost config accepted")
    except ValueError as e:
        print(f"✗ Error: {e}")
    
    # Invalid configurations - caught by validation
    invalid_configs = [
        ("learning_rate > 1", CatBoostConfig(learning_rate=1.5)),
        ("iterations <= 0", CatBoostConfig(iterations=0)),
        ("negative l2_leaf_reg", CatBoostConfig(l2_leaf_reg=-1.0)),
    ]
    
    for description, config_obj in invalid_configs:
        try:
            config_obj.validate()
        except ValueError as e:
            print(f"✓ Invalid config caught ({description}): {e}")


# ============================================================================
# EXAMPLE 4: Model-Specific Configuration Retrieval
# ============================================================================

def example_4_model_specific():
    """Retrieve configuration for a specific model type."""
    print("\n" + "="*70)
    print("EXAMPLE 4: Model-Specific Configuration Retrieval")
    print("="*70)
    
    config = VoughtConfig.initialize(
        catboost_depth=8,
        lgbm_num_leaves=64,
        ridge_alpha=0.5
    )
    
    ensemble = config.get_ensemble_config()
    
    for model_type in ModelType:
        model_config = ensemble.get_config_for_model(model_type)
        print(f"\n{model_type.value.upper()} Configuration:")
        for key, value in model_config.items():
            print(f"   {key}: {value}")


# ============================================================================
# EXAMPLE 5: Experiment Snapshot - Lab Notebook Tracking
# ============================================================================

def example_5_experiment_snapshot():
    """Create snapshots of experiments for reproducibility and tracking."""
    print("\n" + "="*70)
    print("EXAMPLE 5: Experiment Snapshot for Lab Notebook")
    print("="*70)
    
    # Experiment: Hyperparameter Search Run #1
    config_exp1 = VoughtConfig.initialize(
        catboost_learning_rate=0.08,
        catboost_depth=7,
        lgbm_num_leaves=50,
        ridge_alpha=0.2,
        ensemble_n_splits=10,
    )
    
    snapshot_exp1 = config_exp1.experiment_snapshot("HPO_Run_001_LR_Sweep")
    
    print("\n🧪 Experiment Snapshot:")
    print(f"   Name: {snapshot_exp1['experiment_name']}")
    print(f"   Config keys: {list(snapshot_exp1['config'].keys())}")
    
    print("\n   CatBoost Settings:")
    for key, val in snapshot_exp1['config']['catboost'].items():
        print(f"      {key}: {val}")


# ============================================================================
# EXAMPLE 6: Batch Configuration Comparison
# ============================================================================

def example_6_comparison():
    """Compare multiple configurations side-by-side."""
    print("\n" + "="*70)
    print("EXAMPLE 6: Configuration Comparison")
    print("="*70)
    
    configs = {
        "Baseline": VoughtConfig.initialize(),
        "High_LR": VoughtConfig.initialize(
            catboost_learning_rate=0.2,
            lgbm_learning_rate=0.2
        ),
        "Low_LR": VoughtConfig.initialize(
            catboost_learning_rate=0.01,
            lgbm_learning_rate=0.01
        ),
        "Deep_Trees": VoughtConfig.initialize(
            catboost_depth=12,
            lgbm_num_leaves=127
        ),
    }
    
    print("\n📊 Learning Rate Comparison:")
    print(f"{'Config':<20} {'CatBoost LR':<15} {'LGBM LR':<15}")
    print("-" * 50)
    for name, cfg in configs.items():
        cb_lr = cfg.get_catboost_config()['learning_rate']
        lgbm_lr = cfg.get_lgbm_config()['learning_rate']
        print(f"{name:<20} {cb_lr:<15} {lgbm_lr:<15}")


# ============================================================================
# EXAMPLE 7: Production Workflow Pattern
# ============================================================================

def example_7_production_pattern():
    """Real-world pattern: Initialize → Train → Log → Reset"""
    print("\n" + "="*70)
    print("EXAMPLE 7: Production Workflow Pattern")
    print("="*70)
    
    experiments = [
        {"name": "exp_001", "lr": 0.05, "depth": 7},
        {"name": "exp_002", "lr": 0.1, "depth": 8},
        {"name": "exp_003", "lr": 0.02, "depth": 6},
    ]
    
    experiment_log = []
    
    for exp_params in experiments:
        # Step 1: Initialize config for this experiment
        config = VoughtConfig.initialize(
            catboost_learning_rate=exp_params['lr'],
            catboost_depth=exp_params['depth'],
        )
        
        # Step 2: Snapshot the configuration
        snapshot = config.experiment_snapshot(exp_params['name'])
        
        # Step 3: Log the experiment (simulated)
        experiment_log.append({
            'name': exp_params['name'],
            'config': snapshot['config'],
            # In real code: 'score': train_and_evaluate(config),
            'status': '✓ Logged'
        })
        
        print(f"\n✓ {exp_params['name']}: LR={exp_params['lr']}, Depth={exp_params['depth']}")
    
    print(f"\n📋 Logged {len(experiment_log)} experiments for tracking")


# ============================================================================
# MAIN RUNNER
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🧪 VOUGHTCONFIG LAB NOTEBOOK - ML ENSEMBLE CONFIGURATION MANAGEMENT")
    print("="*70)
    
    # Print all default constants for reference
    print_default_constants()
    
    # Run all examples
    example_1_basic_defaults()
    example_2_custom_experiment()
    example_3_validation()
    example_4_model_specific()
    example_5_experiment_snapshot()
    example_6_comparison()
    example_7_production_pattern()
    
    print("\n" + "="*70)
    print("✅ Lab Notebook Complete")
    print("="*70 + "\n")
