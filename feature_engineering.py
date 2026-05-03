"""
Heavy Hitters & Feature Interaction Engineering
Identifies high-impact features and engineers interactions to capture true property value.
Like a real estate appraiser who finds the hidden gold in a property.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Optional, Callable, Any
from enum import Enum
import numpy as np
from collections import Counter


class InteractionType(Enum):
    """Types of feature interactions to engineer."""
    MULTIPLICATIVE = "multiply"      # feature_a * feature_b
    ADDITIVE = "add"                 # feature_a + feature_b
    RATIO = "ratio"                  # feature_a / feature_b (safe division)
    DIFFERENCE = "diff"              # feature_a - feature_b
    POLYNOMIAL = "poly"              # feature_a ** n
    LOG_TRANSFORM = "log"            # log(feature_a)
    SQRT_TRANSFORM = "sqrt"          # sqrt(feature_a)
    CATEGORICAL_CROSS = "cat_cross"  # categorical_a + "_" + categorical_b
    BINNED_INTERACTION = "binned"    # bin_a * bin_b


@dataclass
class HeavyHitter:
    """Represents a high-impact feature identified through analysis."""
    
    name: str
    importance_score: float           # 0-1 scale
    feature_type: str                 # 'numeric', 'categorical', 'datetime'
    missing_rate: float               # proportion of missing values
    cardinality: int                  # number of unique values
    variance: float                   # feature variance (for numeric)
    interaction_potential: float      # how much it benefits from interactions
    reason: str                       # why this is a heavy hitter
    
    def __repr__(self) -> str:
        return (f"HeavyHitter(name={self.name}, importance={self.importance_score:.3f}, "
                f"type={self.feature_type}, interact_score={self.interaction_potential:.3f})")


@dataclass
class FeatureInteraction:
    """Represents an engineered feature interaction."""
    
    feature_a: str
    feature_b: str
    interaction_type: InteractionType
    interaction_name: str             # e.g., "price_x_sqft"
    expected_signal: float            # estimated predictive power (0-1)
    creation_function: Optional[Callable] = None
    
    def __repr__(self) -> str:
        return (f"FeatureInteraction({self.feature_a} {self.interaction_type.value} "
                f"{self.feature_b} -> {self.interaction_name})")


@dataclass
class FeatureInteractionConfig:
    """Configuration for feature interaction engineering."""
    
    max_interactions_per_feature: int = 5
    min_interaction_score: float = 0.5
    interaction_types: List[InteractionType] = field(
        default_factory=lambda: [
            InteractionType.MULTIPLICATIVE,
            InteractionType.RATIO,
            InteractionType.POLYNOMIAL,
        ]
    )
    include_categorical_crosses: bool = True
    max_cardinality_for_crosses: int = 10
    polynomial_degrees: List[int] = field(default_factory=lambda: [2, 3])
    variance_threshold: float = 0.001
    
    def __post_init__(self):
        """Validate configuration."""
        if self.max_interactions_per_feature < 1:
            raise ValueError("max_interactions_per_feature must be >= 1")
        if not 0 <= self.min_interaction_score <= 1:
            raise ValueError("min_interaction_score must be in [0, 1]")


# ============================================================================
# HEAVY HITTERS IDENTIFICATION
# ============================================================================

class HeavyHitterDetector:
    """Identifies high-impact features in a dataset."""
    
    def __init__(self, variance_threshold: float = 0.001):
        self.variance_threshold = variance_threshold
        self.heavy_hitters: List[HeavyHitter] = []
    
    def identify_heavy_hitters(
        self,
        data: np.ndarray,
        feature_names: List[str],
        feature_types: Dict[str, str],
        target: Optional[np.ndarray] = None,
        correlation_threshold: float = 0.1
    ) -> List[HeavyHitter]:
        """
        Identify heavy hitter features based on multiple criteria.
        
        Args:
            data: Feature matrix (n_samples, n_features)
            feature_names: Names of features
            feature_types: Dict mapping feature_name -> type ('numeric', 'categorical', 'datetime')
            target: Target variable (optional, for correlation analysis)
            correlation_threshold: Minimum correlation with target to consider
        
        Returns:
            List of HeavyHitter objects ranked by importance
        """
        self.heavy_hitters = []
        
        for idx, feature_name in enumerate(feature_names):
            feature_col = data[:, idx]
            feature_type = feature_types.get(feature_name, 'numeric')
            
            # Calculate importance metrics
            missing_rate = np.mean(np.isnan(feature_col))
            
            if feature_type == 'numeric':
                hitter = self._analyze_numeric_feature(
                    feature_col, feature_name, missing_rate, target
                )
            elif feature_type == 'categorical':
                hitter = self._analyze_categorical_feature(
                    feature_col, feature_name, missing_rate, target
                )
            else:
                continue
            
            # Only keep heavy hitters with meaningful variance
            if hitter.variance > self.variance_threshold:
                self.heavy_hitters.append(hitter)
        
        # Sort by importance score
        self.heavy_hitters.sort(key=lambda x: x.importance_score, reverse=True)
        return self.heavy_hitters
    
    def _analyze_numeric_feature(
        self,
        feature_col: np.ndarray,
        name: str,
        missing_rate: float,
        target: Optional[np.ndarray]
    ) -> HeavyHitter:
        """Analyze a numeric feature."""
        clean_col = feature_col[~np.isnan(feature_col)]
        
        variance = float(np.var(clean_col)) if len(clean_col) > 0 else 0.0
        std_dev = float(np.std(clean_col)) if len(clean_col) > 0 else 0.0
        
        # Correlation with target (if provided)
        correlation = 0.0
        if target is not None:
            valid_idx = ~np.isnan(feature_col)
            if np.sum(valid_idx) > 1:
                correlation = abs(float(np.corrcoef(feature_col[valid_idx], target[valid_idx])[0, 1])) or 0.0
        
        # Importance score: weighted combination of factors
        importance_score = (
            0.4 * min(std_dev / (std_dev + 1), 1.0) +  # Variance contribution
            0.4 * correlation +                          # Target correlation
            0.2 * (1.0 - missing_rate)                   # Completeness
        )
        
        reason = f"Numeric feature with std={std_dev:.3f}, corr={correlation:.3f}"
        
        return HeavyHitter(
            name=name,
            importance_score=importance_score,
            feature_type='numeric',
            missing_rate=missing_rate,
            cardinality=len(np.unique(clean_col)),
            variance=variance,
            interaction_potential=0.7 * importance_score,  # High potential for interactions
            reason=reason
        )
    
    def _analyze_categorical_feature(
        self,
        feature_col: np.ndarray,
        name: str,
        missing_rate: float,
        target: Optional[np.ndarray]
    ) -> HeavyHitter:
        """Analyze a categorical feature."""
        # For simplicity, treat as strings
        clean_col = feature_col[~np.isnan(feature_col) if feature_col.dtype == float else [True]*len(feature_col)]
        
        cardinality = len(np.unique(clean_col))
        
        # Gini impurity (measure of disorder/informativeness)
        value_counts = Counter(clean_col)
        total = sum(value_counts.values())
        gini = 1.0 - sum((count / total) ** 2 for count in value_counts.values())
        
        # Importance score
        importance_score = (
            0.5 * gini +                        # Informativeness
            0.3 * (1.0 - missing_rate) +        # Completeness
            0.2 * min(cardinality / 100, 1.0)   # Controlled cardinality
        )
        
        reason = f"Categorical with {cardinality} unique values, gini={gini:.3f}"
        
        return HeavyHitter(
            name=name,
            importance_score=importance_score,
            feature_type='categorical',
            missing_rate=missing_rate,
            cardinality=cardinality,
            variance=gini,
            interaction_potential=0.5 * importance_score,  # Lower potential for interactions
            reason=reason
        )
    
    def get_top_heavy_hitters(self, n: int = 10) -> List[HeavyHitter]:
        """Get top N heavy hitters."""
        return self.heavy_hitters[:n]


# ============================================================================
# FEATURE INTERACTION ENGINEERING
# ============================================================================

class InteractionEngineer:
    """Engineers feature interactions to capture complex relationships."""
    
    def __init__(self, config: FeatureInteractionConfig = None):
        self.config = config or FeatureInteractionConfig()
        self.interactions: List[FeatureInteraction] = []
    
    def engineer_interactions(
        self,
        heavy_hitters: List[HeavyHitter],
        data: Optional[np.ndarray] = None
    ) -> List[FeatureInteraction]:
        """
        Engineer interactions between heavy hitter features.
        
        Args:
            heavy_hitters: List of HeavyHitter objects
            data: Optional feature matrix for calculating interaction statistics
        
        Returns:
            List of FeatureInteraction objects
        """
        self.interactions = []
        
        # Process pairs of heavy hitters
        for i, hitter_a in enumerate(heavy_hitters):
            for hitter_b in heavy_hitters[i+1:]:
                # Generate interactions between this pair
                pair_interactions = self._generate_pair_interactions(hitter_a, hitter_b)
                self.interactions.extend(pair_interactions)
        
        # Sort by expected signal
        self.interactions.sort(key=lambda x: x.expected_signal, reverse=True)
        
        # Keep top interactions per feature
        self.interactions = self._filter_top_interactions()
        
        return self.interactions
    
    def _generate_pair_interactions(
        self,
        hitter_a: HeavyHitter,
        hitter_b: HeavyHitter
    ) -> List[FeatureInteraction]:
        """Generate candidate interactions for a pair of features."""
        interactions = []
        
        # Both numeric: multiplicative, ratio, polynomial
        if hitter_a.feature_type == 'numeric' and hitter_b.feature_type == 'numeric':
            interactions.extend(self._numeric_numeric_interactions(hitter_a, hitter_b))
        
        # Both categorical: cross
        elif hitter_a.feature_type == 'categorical' and hitter_b.feature_type == 'categorical':
            if self.config.include_categorical_crosses:
                interactions.extend(self._categorical_categorical_interactions(hitter_a, hitter_b))
        
        # Mixed: ratio or difference
        elif hitter_a.feature_type == 'numeric' and hitter_b.feature_type == 'categorical':
            interactions.extend(self._numeric_categorical_interactions(hitter_a, hitter_b))
        
        return interactions
    
    def _numeric_numeric_interactions(
        self,
        hitter_a: HeavyHitter,
        hitter_b: HeavyHitter
    ) -> List[FeatureInteraction]:
        """Create numeric x numeric interactions."""
        interactions = []
        
        combined_importance = (hitter_a.importance_score + hitter_b.importance_score) / 2
        base_signal = combined_importance * 0.8
        
        # Multiplicative: captures compounding effects
        interactions.append(FeatureInteraction(
            feature_a=hitter_a.name,
            feature_b=hitter_b.name,
            interaction_type=InteractionType.MULTIPLICATIVE,
            interaction_name=f"{hitter_a.name}_x_{hitter_b.name}",
            expected_signal=base_signal * 1.0,
        ))
        
        # Ratio: captures relative effects
        interactions.append(FeatureInteraction(
            feature_a=hitter_a.name,
            feature_b=hitter_b.name,
            interaction_type=InteractionType.RATIO,
            interaction_name=f"{hitter_a.name}_div_{hitter_b.name}",
            expected_signal=base_signal * 0.7,
        ))
        
        # Polynomial: captures non-linearity
        for degree in self.config.polynomial_degrees:
            interactions.append(FeatureInteraction(
                feature_a=hitter_a.name,
                feature_b=hitter_a.name,
                interaction_type=InteractionType.POLYNOMIAL,
                interaction_name=f"{hitter_a.name}_pow_{degree}",
                expected_signal=base_signal * (0.9 if degree == 2 else 0.6),
            ))
        
        return interactions
    
    def _categorical_categorical_interactions(
        self,
        hitter_a: HeavyHitter,
        hitter_b: HeavyHitter
    ) -> List[FeatureInteraction]:
        """Create categorical x categorical interactions."""
        # Only create cross if both have reasonable cardinality
        if (hitter_a.cardinality <= self.config.max_cardinality_for_crosses and
            hitter_b.cardinality <= self.config.max_cardinality_for_crosses):
            
            combined_importance = (hitter_a.importance_score + hitter_b.importance_score) / 2
            
            return [FeatureInteraction(
                feature_a=hitter_a.name,
                feature_b=hitter_b.name,
                interaction_type=InteractionType.CATEGORICAL_CROSS,
                interaction_name=f"{hitter_a.name}_{hitter_b.name}",
                expected_signal=combined_importance * 0.75,
            )]
        
        return []
    
    def _numeric_categorical_interactions(
        self,
        hitter_numeric: HeavyHitter,
        hitter_cat: HeavyHitter
    ) -> List[FeatureInteraction]:
        """Create numeric x categorical interactions."""
        combined_importance = (hitter_numeric.importance_score + hitter_cat.importance_score) / 2
        
        # Ratio of numeric by category level
        return [FeatureInteraction(
            feature_a=hitter_numeric.name,
            feature_b=hitter_cat.name,
            interaction_type=InteractionType.RATIO,
            interaction_name=f"{hitter_numeric.name}_by_{hitter_cat.name}",
            expected_signal=combined_importance * 0.65,
        )]
    
    def _filter_top_interactions(self) -> List[FeatureInteraction]:
        """Keep only top interactions per feature."""
        feature_interaction_map: Dict[str, List[FeatureInteraction]] = {}
        
        for interaction in self.interactions:
            for feature in [interaction.feature_a, interaction.feature_b]:
                if feature not in feature_interaction_map:
                    feature_interaction_map[feature] = []
                feature_interaction_map[feature].append(interaction)
        
        # Select top interactions per feature
        filtered = set()
        for feature, interactions in feature_interaction_map.items():
            top_n = min(self.config.max_interactions_per_feature, len(interactions))
            for interaction in interactions[:top_n]:
                if interaction.expected_signal >= self.config.min_interaction_score:
                    filtered.add(interaction)
        
        return list(filtered)
    
    def get_top_interactions(self, n: int = 10) -> List[FeatureInteraction]:
        """Get top N interactions by expected signal."""
        return self.interactions[:n]


# ============================================================================
# PROPERTY VALUE ANALYSIS (Real Estate Example)
# ============================================================================

class PropertyValueAnalyzer:
    """
    Specialized analyzer for real estate property valuation.
    Demonstrates how to find the hidden gold in property features.
    """
    
    @staticmethod
    def property_heavy_hitters_analysis(property_data: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Analyze property features to identify true value drivers.
        
        Example property features:
        - location_score: neighborhood quality (1-10)
        - sqft: total square footage
        - bedrooms: number of bedrooms
        - bathrooms: number of bathrooms
        - age: age in years
        - garage_spaces: number of parking spaces
        - lot_size: land size in acres
        """
        detector = HeavyHitterDetector()
        
        feature_names = list(property_data.keys())
        feature_types = {
            'location_score': 'numeric',
            'sqft': 'numeric',
            'bedrooms': 'numeric',
            'bathrooms': 'numeric',
            'age': 'numeric',
            'garage_spaces': 'numeric',
            'lot_size': 'numeric',
            'property_type': 'categorical',
            'neighborhood': 'categorical',
        }
        
        return {
            'feature_names': feature_names,
            'feature_types': feature_types,
            'detector': detector
        }
    
    @staticmethod
    def property_value_insights() -> Dict[str, str]:
        """Explain what interactions capture true property value."""
        return {
            'sqft_x_location': 'Premium location amplifies per-sqft value',
            'sqft_div_age': 'Modern construction efficiency vs old buildings',
            'bathrooms_x_bedrooms': 'Luxury factor (more baths per bed = high-end)',
            'lot_size_x_location': 'Land value in premium neighborhoods',
            'garage_x_sqft': 'Parking premium for larger homes',
            'location_pow_2': 'Non-linear effect of neighborhood prestige',
        }


# ============================================================================
# SUMMARY & UTILITY FUNCTIONS
# ============================================================================

def print_heavy_hitters_report(heavy_hitters: List[HeavyHitter], top_n: int = 10) -> None:
    """Pretty print heavy hitters analysis report."""
    print("\n" + "="*80)
    print("🏆 HEAVY HITTERS ANALYSIS REPORT")
    print("="*80)
    
    for idx, hitter in enumerate(heavy_hitters[:top_n], 1):
        print(f"\n{idx}. {hitter.name}")
        print(f"   Importance Score:       {hitter.importance_score:.3f}")
        print(f"   Type:                   {hitter.feature_type}")
        print(f"   Cardinality:            {hitter.cardinality}")
        print(f"   Missing Rate:           {hitter.missing_rate:.1%}")
        print(f"   Interaction Potential:  {hitter.interaction_potential:.3f}")
        print(f"   Reason:                 {hitter.reason}")


def print_interactions_report(interactions: List[FeatureInteraction], top_n: int = 15) -> None:
    """Pretty print feature interactions analysis report."""
    print("\n" + "="*80)
    print("⚡ ENGINEERED FEATURE INTERACTIONS REPORT")
    print("="*80)
    
    for idx, interaction in enumerate(interactions[:top_n], 1):
        print(f"\n{idx}. {interaction.interaction_name}")
        print(f"   Type:             {interaction.interaction_type.value}")
        print(f"   Features:         {interaction.feature_a} & {interaction.feature_b}")
        print(f"   Expected Signal:  {interaction.expected_signal:.3f}")
