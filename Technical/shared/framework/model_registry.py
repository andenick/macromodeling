"""
Unified Model Registry
========================

Queryable catalog of all 53 models. Answers any question
about any model: mechanisms, parameters, capabilities,
translations, comparisons.
"""

import pandas as pd
from typing import Dict, List, Optional, Any
try:
    from .base_model import MECHANISMS, mechanism_matrix
    from .concept_map import CONCEPT_MAP, COLLISIONS, translate_concept, get_collision_warning
except ImportError:
    from base_model import MECHANISMS, mechanism_matrix
    from concept_map import CONCEPT_MAP, COLLISIONS, translate_concept, get_collision_warning


class Registry:
    """Central registry for all MacroModeling models."""

    def __init__(self):
        self._models = {}
        self._cards = {}

    def register(self, name: str, model: Any, tradition: str = None):
        """Register a model instance."""
        self._models[name] = model
        if tradition is None:
            tradition = getattr(model, 'tradition', 'unknown')
        try:
            self._cards[name] = model.model_card()
        except Exception:
            self._cards[name] = None

    def register_many(self, models: Dict[str, Any]):
        """Register multiple models at once."""
        for name, model in models.items():
            self.register(name, model)

    def query(self, mechanism: str = None, tradition: str = None,
              has_output: bool = None, can_shock: str = None) -> List[str]:
        """Query models by criteria."""
        results = list(self._models.keys())

        if tradition:
            results = [n for n in results if getattr(self._models[n], 'tradition', '') == tradition]

        if mechanism:
            results = [n for n in results
                      if self._cards.get(n) and mechanism in (self._cards[n].mechanisms or [])]

        if has_output is not None:
            results = [n for n in results
                      if bool(getattr(self._models[n], 'OUTPUT_MAP', {}).get('output')) == has_output]

        if can_shock:
            shock_map = getattr(type, 'SHOCK_MAP', {})
            results = [n for n in results
                      if getattr(self._models[n], 'SHOCK_MAP', {}).get(can_shock) is not None]

        return results

    def translate(self, param: str, from_tradition: str, to_tradition: str) -> str:
        """Translate a parameter between traditions."""
        warning = get_collision_warning(param)
        if warning:
            return f"WARNING: {warning}"

        for concept, mapping in CONCEPT_MAP.items():
            if mapping.get(from_tradition) == param:
                return translate_concept(concept, from_tradition, to_tradition)

        return f"No translation found for '{param}' from {from_tradition}"

    def mechanism_matrix(self) -> pd.DataFrame:
        """Generate the full mechanism matrix."""
        return mechanism_matrix(list(self._models.values()))

    def capability_matrix(self) -> pd.DataFrame:
        """Generate capability matrix from OUTPUT_MAPs."""
        rows = []
        for name, model in self._models.items():
            omap = getattr(model, 'OUTPUT_MAP', {})
            row = {'model': name, 'tradition': getattr(model, 'tradition', '')}
            for key in ['output', 'employment', 'inflation', 'interest_rate', 'distribution']:
                row[key] = omap.get(key) is not None
            rows.append(row)
        return pd.DataFrame(rows)

    def model_info(self, name: str) -> Dict:
        """Full information about a single model."""
        model = self._models.get(name)
        if model is None:
            return {'error': f'Model {name} not found'}

        card = self._cards.get(name)
        omap = getattr(model, 'OUTPUT_MAP', {})
        shock_map = getattr(model, 'SHOCK_MAP', {})

        info = {
            'name': name,
            'tradition': getattr(model, 'tradition', ''),
            'n_equations': card.n_equations if card else 0,
            'mechanisms': card.mechanisms if card else [],
            'output_map': {k: v for k, v in omap.items() if v is not None},
            'shock_map': {k: v for k, v in shock_map.items() if v is not None},
            'parameters': dict(model.parameters) if hasattr(model, 'parameters') else {},
            'solution_method': card.solution_method if card else 'unknown',
            'source': card.source_reference if card else '',
        }
        return info

    def compare(self, model_a: str, model_b: str) -> Dict:
        """Compare two models."""
        info_a = self.model_info(model_a)
        info_b = self.model_info(model_b)

        shared_mechs = set(info_a.get('mechanisms', [])) & set(info_b.get('mechanisms', []))
        unique_a = set(info_a.get('mechanisms', [])) - set(info_b.get('mechanisms', []))
        unique_b = set(info_b.get('mechanisms', [])) - set(info_a.get('mechanisms', []))

        shared_outputs = set(k for k, v in info_a.get('output_map', {}).items() if v) & \
                         set(k for k, v in info_b.get('output_map', {}).items() if v)

        return {
            'model_a': model_a, 'model_b': model_b,
            'tradition_a': info_a['tradition'], 'tradition_b': info_b['tradition'],
            'shared_mechanisms': list(shared_mechs),
            'unique_to_a': list(unique_a),
            'unique_to_b': list(unique_b),
            'shared_outputs': list(shared_outputs),
            'mechanism_distance': len(unique_a) + len(unique_b),
        }

    def summary(self) -> str:
        """Print registry summary."""
        traditions = {}
        for name, model in self._models.items():
            t = getattr(model, 'tradition', 'unknown')
            traditions[t] = traditions.get(t, 0) + 1

        lines = [f"MacroModeling Registry: {len(self._models)} models"]
        for t, count in sorted(traditions.items(), key=lambda x: -x[1]):
            lines.append(f"  {t}: {count}")
        return "\n".join(lines)
