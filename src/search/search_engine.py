"""
Hierarchical Search Engine

Production-ready search engine with faceted filtering using hierarchical classifications.
"""

import json
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn.functional as F


class HierarchicalSearchEngine:
    """
    Search engine that uses hierarchical classifications for faceted search.

    Features:
    - Multi-level faceted filtering
    - Confidence-based ranking
    - Real-time inference
    - Category-aware search results

    Args:
        model: Trained hierarchical classifier
        hierarchy_names: Names of categories at each level
        device: Device for inference

    Example:
        >>> search_engine = HierarchicalSearchEngine(model, hierarchy_names)
        >>> results = search_engine.search(features, filters={0: [0, 1, 2]}, top_k=10)
    """

    def __init__(
        self, model: torch.nn.Module, hierarchy_names: List[List[str]], device: str = "cpu"
    ):
        self.model = model
        self.hierarchy_names = hierarchy_names
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

        self.num_levels = len(hierarchy_names)

    def predict(
        self, features: torch.Tensor, return_probs: bool = False, return_top_k: int = 1
    ) -> Dict:
        """
        Predict hierarchical categories for given features.

        Args:
            features: Input features [batch, feature_dim]
            return_probs: Whether to return probabilities
            return_top_k: Number of top predictions to return per level

        Returns:
            Dictionary with predictions at each level
        """
        features = features.to(self.device)

        with torch.no_grad():
            predictions = self.model(features)

            results: List[Dict[str, Any]] = []
            for level_idx, (pred, names) in enumerate(zip(predictions, self.hierarchy_names)):
                probs = F.softmax(pred, dim=-1)

                # Get top-k predictions
                top_probs, top_indices = torch.topk(probs, k=min(return_top_k, len(names)), dim=-1)

                level_results: Dict[str, Any] = {
                    "level": level_idx,
                    "level_name": f"level_{level_idx}",
                    "predictions": [],
                }

                # Process each sample in batch
                for sample_idx in range(features.size(0)):
                    sample_preds = []
                    for k in range(top_indices.size(1)):
                        class_idx = int(top_indices[sample_idx, k].item())
                        prob = int(top_probs[sample_idx, k].item())

                        pred_dict = {
                            "class_id": class_idx,
                            "category_name": names[class_idx],
                        }

                        if return_probs:
                            pred_dict["probability"] = prob

                        sample_preds.append(pred_dict)

                    level_results["predictions"].append(sample_preds)

                results.append(level_results)

            return {"predictions": results}

    def faceted_search(
        self,
        features: torch.Tensor,
        filters: Optional[Dict[int, List[int]]] = None,
        top_k: int = 10,
        min_confidence: float = 0.0,
    ) -> List[Dict]:
        """
        Perform faceted search with hierarchical filtering.

        Args:
            features: Product features to search [num_items, feature_dim]
            filters: Dict mapping level_idx -> list of allowed class indices
            top_k: Number of results to return
            min_confidence: Minimum confidence threshold (0-1)

        Returns:
            List of ranked search results
        """
        features = features.to(self.device)

        with torch.no_grad():
            predictions = self.model(features)

            # Convert to probabilities
            probs_per_level = [F.softmax(pred, dim=-1) for pred in predictions]
            pred_classes = [torch.argmax(probs, dim=-1) for probs in probs_per_level]

            # Apply hierarchical filters
            mask = torch.ones(features.size(0), dtype=torch.bool, device=self.device)

            if filters:
                for level_idx, allowed_classes in filters.items():
                    if level_idx < len(pred_classes):
                        level_preds = pred_classes[level_idx]
                        level_mask = torch.zeros_like(level_preds, dtype=torch.bool)

                        for allowed_class in allowed_classes:
                            level_mask |= level_preds == allowed_class

                        mask &= level_mask

            # Calculate confidence scores (average max probability across levels)
            confidence_scores = torch.stack(
                [probs.max(dim=-1)[0] for probs in probs_per_level], dim=1
            ).mean(dim=1)

            # Apply confidence threshold
            mask &= confidence_scores >= min_confidence

            # Get filtered indices
            filtered_indices = mask.nonzero(as_tuple=True)[0]

            if len(filtered_indices) == 0:
                return []

            # Get scores for filtered items
            filtered_scores = confidence_scores[filtered_indices]

            # Sort by score
            sorted_indices = torch.argsort(filtered_scores, descending=True)

            # Build results
            results: List[Dict[str, Any]] = []
            for i in sorted_indices[:top_k]:
                idx = int(filtered_indices[i].item())

                result: Dict[str, Any] = {
                    "index": idx,
                    "confidence": filtered_scores[i].item(),
                    "categories": [],
                }

                # Add category predictions at each level
                for level_idx, (names, preds, probs) in enumerate(
                    zip(self.hierarchy_names, pred_classes, probs_per_level)
                ):
                    class_id = int(preds[idx].item())
                    prob = int(probs[idx, class_id].item())
                    result["categories"].append(
                        {
                            "level": level_idx,
                            "class_id": class_id,
                            "name": names[class_id],
                            "probability": prob,
                        }
                    )

                results.append(result)

            return results

    def get_available_facets(
        self, features: torch.Tensor, current_filters: Optional[Dict[int, List[int]]] = None
    ) -> Dict[int, List[Tuple[int, str, int]]]:
        """
        Get available facet options based on current filters.

        Useful for building dynamic filter UI that shows only valid options.

        Args:
            features: All product features
            current_filters: Currently applied filters

        Returns:
            Dict mapping level_idx -> list of (class_id, name, count) tuples
        """
        features = features.to(self.device)

        with torch.no_grad():
            predictions = self.model(features)
            pred_classes = [torch.argmax(pred, dim=-1) for pred in predictions]

            # Apply current filters to get valid items
            mask = torch.ones(features.size(0), dtype=torch.bool, device=self.device)

            if current_filters:
                for level_idx, allowed_classes in current_filters.items():
                    if level_idx < len(pred_classes):
                        level_mask = torch.zeros_like(pred_classes[level_idx], dtype=torch.bool)
                        for allowed_class in allowed_classes:
                            level_mask |= pred_classes[level_idx] == allowed_class
                        mask &= level_mask

            # Count available options at each level
            available_facets = {}

            for level_idx in range(self.num_levels):
                # Get predictions for valid items
                level_preds = pred_classes[level_idx][mask]

                # Count occurrences of each class
                unique_classes, counts = torch.unique(level_preds, return_counts=True)

                # Build facet list
                facets = []
                for class_id, count in zip(unique_classes.tolist(), counts.tolist()):
                    name = self.hierarchy_names[level_idx][int(class_id)]
                    facets.append((class_id, name, count))

                # Sort by count (most common first)
                facets.sort(key=lambda x: x[2], reverse=True)
                available_facets[level_idx] = facets

            return available_facets

    def export_predictions(
        self, features: torch.Tensor, output_path: str, output_format: str = "json"
    ):
        """
        Export predictions to file.

        Args:
            features: Input features
            output_path: Output file path
            output_format: Output format ('json' or 'csv')
        """
        predictions = self.predict(features, return_probs=True)

        if output_format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(predictions, f, indent=2)

        elif output_format == "csv":

            # Flatten predictions to CSV format
            rows = []
            num_samples = len(predictions["predictions"][0]["predictions"])

            for sample_idx in range(num_samples):
                row = {"sample_id": sample_idx}

                for level_result in predictions["predictions"]:
                    level = level_result["level"]
                    pred = level_result["predictions"][sample_idx][0]  # Top prediction

                    row[f"level_{level}_class_id"] = pred["class_id"]
                    row[f"level_{level}_category"] = pred["category_name"]
                    row[f"level_{level}_probability"] = pred["probability"]

                rows.append(row)

            df = pd.DataFrame(rows)
            df.to_csv(output_path, index=False)

        else:
            raise ValueError(f"Unsupported format: {output_format}")

        print(f"Predictions exported to {output_path}")


class RecommendationEngine:
    """
    Recommendation engine using hierarchical classifications.

    Recommends similar products based on category similarity.
    """

    def __init__(  # pylint: disable=too-few-public-methods
        self,
        search_engine: HierarchicalSearchEngine,
        similarity_weights: Optional[List[float]] = None,
    ):
        """
        Args:
            search_engine: Hierarchical search engine
            similarity_weights: Weight for each hierarchy level (higher levels = more important)
        """
        self.search_engine = search_engine

        if similarity_weights is None:
            # Default: give more weight to higher levels
            num_levels = search_engine.num_levels
            self.similarity_weights = [2 ** (num_levels - i - 1) for i in range(num_levels)]
        else:
            self.similarity_weights = similarity_weights

    def recommend_similar(
        self, query_features: torch.Tensor, candidate_features: torch.Tensor, top_k: int = 10
    ) -> List[Dict]:
        """
        Recommend items similar to query based on hierarchical categories.

        Args:
            query_features: Features of query item [1, feature_dim]
            candidate_features: Features of candidate items [num_items, feature_dim]
            top_k: Number of recommendations to return

        Returns:
            List of recommended items with similarity scores
        """
        # Get predictions for query and candidates
        query_pred = self.search_engine.predict(query_features, return_probs=True)
        candidate_preds = self.search_engine.predict(candidate_features, return_probs=True)

        # Calculate similarity scores
        similarity_scores = []
        num_candidates = len(candidate_preds["predictions"][0]["predictions"])

        for cand_idx in range(num_candidates):
            score = 0.0

            for level_idx, weight in enumerate(self.similarity_weights):
                # Get query and candidate categories at this level
                query_cat = query_pred["predictions"][level_idx]["predictions"][0][0]["class_id"]
                cand_cat = candidate_preds["predictions"][level_idx]["predictions"][cand_idx][0][
                    "class_id"
                ]

                # Add to score if categories match
                if query_cat == cand_cat:
                    score += weight

            similarity_scores.append((cand_idx, score))

        # Sort by similarity
        similarity_scores.sort(key=lambda x: x[1], reverse=True)

        # Build recommendations
        recommendations = []
        for idx, score in similarity_scores[:top_k]:
            rec = {
                "index": int(idx),
                "similarity_score": score,
                "categories": [
                    level["predictions"][int(idx)][0]["category_name"]
                    for level in candidate_preds["predictions"]
                ],
            }
            recommendations.append(rec)

        return recommendations
