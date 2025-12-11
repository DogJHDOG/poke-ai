"""
TCG Recommendation System Evaluation
추천 시스템 평가 지표 구현
"""

import numpy as np
from typing import Dict, List, Set, Tuple
from collections import defaultdict
import random
from deck_parser import DeckParser
from recommander import DeckCompletionRecommender

class RecommenderEvaluator:
    """추천 시스템 평가 클래스"""
    
    def __init__(self, recommender: DeckCompletionRecommender):
        """
        Args:
            recommender: 평가할 추천 시스템
        """
        self.recommender = recommender
        self.parser = recommender.parser
    
    
    # ========================================
    # Ground Truth 생성
    # ========================================
    def generate_ground_truth(
        self,
        deck: Dict,
        train_ratio: float = 0.7
    ) -> Tuple[Set[str], Set[str]]:
        """
        실제 덱을 Train/Test로 분할
        
        Train: 사용자가 이미 보유한 카드 (70%)
        Test: 추천해야 하는 카드 (30%)
        
        Args:
            deck: 평가할 덱
            train_ratio: Train 비율
        
        Returns:
            (train_cards, test_cards) 튜플
        """
        all_cards = list(deck['cards'])
        random.shuffle(all_cards)
        
        split_point = int(len(all_cards) * train_ratio)
        train_cards = set(all_cards[:split_point])
        test_cards = set(all_cards[split_point:])
        
        return train_cards, test_cards
    
    
    # ========================================
    # Metric 1: DCR@K (Deck Completion Rate)
    # ========================================
    def calculate_dcr_at_k(
        self,
        recommendations: List[Tuple[str, float, Dict]],
        ground_truth: Set[str],
        k: int = 10
    ) -> float:
        """
        DCR@K: Top-K 추천 중 실제 필요한 카드 비율
        
        DCR@K = (Top-K 추천 중 Ground Truth에 있는 카드 수) / K
        
        Args:
            recommendations: 추천 결과 리스트
            ground_truth: 정답 카드 세트
            k: 평가할 추천 개수
        
        Returns:
            0~1 사이 DCR 값
        """
        if not recommendations:
            return 0.0
        
        top_k_recs = recommendations[:k]
        recommended_cards = {card for card, _, _ in top_k_recs}
        
        # Ground Truth와 겹치는 카드 수
        hits = len(recommended_cards.intersection(ground_truth))
        
        dcr = hits / k if k > 0 else 0.0
        return dcr
    
    
    # ========================================
    # Metric 2: Coverage Rate (CR)
    # ========================================
    def calculate_coverage_rate(
        self,
        train_cards: Set[str],
        recommendations: List[Tuple[str, float, Dict]],
        target_deck: Dict
    ) -> float:
        """
        Coverage Rate: 추천 후 덱 완성도 증가율
        
        CR = (추천 후 완성도) - (현재 완성도)
        
        Args:
            train_cards: 사용자 보유 카드
            recommendations: 추천 결과
            target_deck: 목표 덱
        
        Returns:
            완성도 증가율 (%)
        """
        target_cards = target_deck['cards']
        
        # 현재 완성도
        current_owned = train_cards.intersection(target_cards)
        current_completion = len(current_owned) / len(target_cards) if target_cards else 0
        
        # 추천 카드 추가 후 완성도
        recommended_cards = {card for card, _, _ in recommendations}
        updated_owned = train_cards.union(recommended_cards)
        updated_owned = updated_owned.intersection(target_cards)
        updated_completion = len(updated_owned) / len(target_cards) if target_cards else 0
        
        # 증가율
        coverage_rate = updated_completion - current_completion
        
        return coverage_rate
    
    
    # ========================================
    # Metric 3: Precision@K & Recall@K
    # ========================================
    def calculate_precision_recall(
        self,
        recommendations: List[Tuple[str, float, Dict]],
        ground_truth: Set[str],
        k: int = 10
    ) -> Tuple[float, float]:
        """
        Precision@K: 추천 중 정답 비율
        Recall@K: 정답 중 추천된 비율
        
        Precision = TP / (TP + FP) = 추천된 정답 / 전체 추천
        Recall = TP / (TP + FN) = 추천된 정답 / 전체 정답
        
        Args:
            recommendations: 추천 결과
            ground_truth: 정답 카드
            k: 평가할 개수
        
        Returns:
            (precision, recall) 튜플
        """
        if not recommendations or not ground_truth:
            return 0.0, 0.0
        
        top_k_recs = recommendations[:k]
        recommended_cards = {card for card, _, _ in top_k_recs}
        
        # True Positives
        tp = len(recommended_cards.intersection(ground_truth))
        
        # Precision
        precision = tp / len(recommended_cards) if recommended_cards else 0.0
        
        # Recall
        recall = tp / len(ground_truth) if ground_truth else 0.0
        
        return precision, recall
    
    
    def calculate_f1_score(
        self,
        precision: float,
        recall: float
    ) -> float:
        """
        F1 Score: Precision과 Recall의 조화 평균
        
        F1 = 2 * (P * R) / (P + R)
        """
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1
    
    
    # ========================================
    # Metric 4: NDCG (Normalized DCG)
    # ========================================
    def calculate_dcg(
        self,
        recommendations: List[Tuple[str, float, Dict]],
        ground_truth: Set[str],
        k: int = 10
    ) -> float:
        """
        DCG (Discounted Cumulative Gain)
        
        DCG = Σ (rel_i / log2(i + 1))
        
        rel_i = 1 if 추천된 카드가 정답, 0 otherwise
        
        Args:
            recommendations: 추천 결과 (순위 순서대로)
            ground_truth: 정답 카드
            k: 평가할 개수
        
        Returns:
            DCG 값
        """
        dcg = 0.0
        top_k_recs = recommendations[:k]
        
        for i, (card, _, _) in enumerate(top_k_recs, start=1):
            relevance = 1.0 if card in ground_truth else 0.0
            dcg += relevance / np.log2(i + 1)
        
        return dcg
    
    
    def calculate_ndcg(
        self,
        recommendations: List[Tuple[str, float, Dict]],
        ground_truth: Set[str],
        k: int = 10
    ) -> float:
        """
        NDCG (Normalized DCG)
        
        NDCG = DCG / IDCG
        
        IDCG: Ideal DCG (완벽한 순위일 때)
        
        Args:
            recommendations: 추천 결과
            ground_truth: 정답 카드
            k: 평가할 개수
        
        Returns:
            0~1 사이 NDCG 값
        """
        # Actual DCG
        dcg = self.calculate_dcg(recommendations, ground_truth, k)
        
        # Ideal DCG (모든 정답이 앞에 있을 때)
        ideal_relevances = [1.0] * min(len(ground_truth), k)
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevances))
        
        # Normalize
        ndcg = dcg / idcg if idcg > 0 else 0.0
        
        return ndcg
    
    
    # ========================================
    # 종합 평가
    # ========================================
    def evaluate_single_deck(
        self,
        deck: Dict,
        target_archetype: str,
        train_ratio: float = 0.7,
        k: int = 10
    ) -> Dict:
        """
        단일 덱에 대한 종합 평가
        
        Args:
            deck: 평가할 덱
            target_archetype: 아키타입명
            train_ratio: Train 비율
            k: Top-K
        
        Returns:
            평가 결과 딕셔너리
        """
        # Ground Truth 생성
        train_cards, test_cards = self.generate_ground_truth(deck, train_ratio)
        
        # 추천 실행
        recommendations = self.recommender.recommend(
            user_cards=train_cards,
            target_archetype=target_archetype,
            top_k=k,
            similar_deck_count=5
        )
        
        if not recommendations:
            return {
                'error': 'No recommendations generated',
                'train_size': len(train_cards),
                'test_size': len(test_cards)
            }
        
        # 각 지표 계산
        dcr = self.calculate_dcr_at_k(recommendations, test_cards, k)
        cr = self.calculate_coverage_rate(train_cards, recommendations, deck)
        precision, recall = self.calculate_precision_recall(recommendations, test_cards, k)
        f1 = self.calculate_f1_score(precision, recall)
        ndcg = self.calculate_ndcg(recommendations, test_cards, k)
        
        return {
            'deck_player': deck['player'],
            'deck_rank': deck['rank'],
            'train_size': len(train_cards),
            'test_size': len(test_cards),
            'dcr@k': dcr,
            'coverage_rate': cr,
            'precision@k': precision,
            'recall@k': recall,
            'f1@k': f1,
            'ndcg@k': ndcg
        }
    
    
    def evaluate_archetype(
        self,
        target_archetype: str,
        train_ratio: float = 0.7,
        k: int = 10,
        num_iterations: int = 3
    ) -> Dict:
        """
        아키타입 전체 평가 (Cross-Validation)
        
        각 덱을 여러 번 샘플링하여 평균 성능 측정
        
        Args:
            target_archetype: 평가할 아키타입
            train_ratio: Train 비율
            k: Top-K
            num_iterations: 반복 횟수
        
        Returns:
            평가 결과 요약
        """
        archetype_decks = self.parser.get_archetype_decks(target_archetype)
        
        if len(archetype_decks) < 2:
            return {
                'error': f'Not enough decks for archetype: {target_archetype}',
                'deck_count': len(archetype_decks)
            }
        
        all_results = []
        
        print(f"\n{'='*70}")
        print(f"🔬 아키타입 평가: {target_archetype}")
        print(f"{'='*70}")
        print(f"평가 덱 수: {len(archetype_decks)}개")
        print(f"반복 횟수: {num_iterations}회")
        print(f"Train/Test 비율: {train_ratio:.0%}/{1-train_ratio:.0%}")
        print(f"Top-K: {k}")
        
        # 각 덱에 대해 여러 번 평가
        for deck in archetype_decks:
            for iteration in range(num_iterations):
                result = self.evaluate_single_deck(
                    deck,
                    target_archetype,
                    train_ratio,
                    k
                )
                
                if 'error' not in result:
                    all_results.append(result)
        
        if not all_results:
            return {'error': 'No valid evaluations'}
        
        # 평균 계산
        avg_metrics = {
            'dcr@k': np.mean([r['dcr@k'] for r in all_results]),
            'coverage_rate': np.mean([r['coverage_rate'] for r in all_results]),
            'precision@k': np.mean([r['precision@k'] for r in all_results]),
            'recall@k': np.mean([r['recall@k'] for r in all_results]),
            'f1@k': np.mean([r['f1@k'] for r in all_results]),
            'ndcg@k': np.mean([r['ndcg@k'] for r in all_results])
        }
        
        # 표준편차
        std_metrics = {
            'dcr@k_std': np.std([r['dcr@k'] for r in all_results]),
            'coverage_rate_std': np.std([r['coverage_rate'] for r in all_results]),
            'precision@k_std': np.std([r['precision@k'] for r in all_results]),
            'recall@k_std': np.std([r['recall@k'] for r in all_results]),
            'f1@k_std': np.std([r['f1@k'] for r in all_results]),
            'ndcg@k_std': np.std([r['ndcg@k'] for r in all_results])
        }
        
        return {
            'archetype': target_archetype,
            'deck_count': len(archetype_decks),
            'total_evaluations': len(all_results),
            'avg_metrics': avg_metrics,
            'std_metrics': std_metrics,
            'all_results': all_results
        }
    
    
    # ========================================
    # 결과 출력
    # ========================================
    def print_evaluation_results(self, results: Dict):
        """
        평가 결과 출력
        
        Args:
            results: evaluate_archetype() 결과
        """
        if 'error' in results:
            print(f"\n⚠️  {results['error']}")
            return
        
        avg = results['avg_metrics']
        std = results['std_metrics']
        
        print(f"\n{'='*70}")
        print(f"📊 평가 결과 요약")
        print(f"{'='*70}")
        print(f"아키타입: {results['archetype']}")
        print(f"평가 횟수: {results['total_evaluations']}회")
        print(f"\n{'지표':<20} {'평균':>12} {'표준편차':>12} {'목표':>10}")
        print("-" * 70)
        
        metrics_info = [
            ('DCR@10', 'dcr@k', '≥ 80%'),
            ('Coverage Rate', 'coverage_rate', '≥ +20%'),
            ('Precision@10', 'precision@k', '≥ 70%'),
            ('Recall@10', 'recall@k', '≥ 60%'),
            ('F1@10', 'f1@k', '≥ 65%'),
            ('NDCG@10', 'ndcg@k', '≥ 0.70')
        ]
        
        for name, key, target in metrics_info:
            avg_val = avg[key]
            std_val = std[f'{key}_std']
            
            # 포맷팅
            if 'rate' in key:
                avg_str = f"{avg_val:>11.1%}"
                std_str = f"{std_val:>11.1%}"
            else:
                avg_str = f"{avg_val:>12.3f}"
                std_str = f"{std_val:>12.3f}"
            
            print(f"{name:<20} {avg_str} {std_str} {target:>10}")
        
        # 목표 달성 여부
        print(f"\n{'='*70}")
        print("🎯 목표 달성 여부")
        print(f"{'='*70}")
        
        targets = {
            'DCR@10': (avg['dcr@k'], 0.80),
            'Coverage Rate': (avg['coverage_rate'], 0.20),
            'NDCG@10': (avg['ndcg@k'], 0.70)
        }
        
        for metric, (value, threshold) in targets.items():
            status = "✅ 달성" if value >= threshold else "❌ 미달성"
            if 'Rate' in metric:
                print(f"{metric:<20}: {value:>6.1%} (목표: {threshold:>6.1%}) {status}")
            else:
                print(f"{metric:<20}: {value:>6.3f} (목표: {threshold:>6.2f}) {status}")


# ========================================
# 사용 예시
# ========================================
def main():
    """평가 시스템 데모"""
    
    print("="*70)
    print("TCG Recommendation System Evaluation")
    print("="*70)
    
    # 1. 추천 시스템 초기화
    recommender = DeckCompletionRecommender('tournament_546_detailed_20251209_162707.json')
    
    # 2. 평가자 초기화
    evaluator = RecommenderEvaluator(recommender)
    
    # 3. 아키타입 평가
    target_archetype = "Gardevoir Jellicent"
    
    results = evaluator.evaluate_archetype(
        target_archetype=target_archetype,
        train_ratio=0.7,
        k=10,
        num_iterations=5  # 각 덱당 5번 평가
    )
    
    # 4. 결과 출력
    evaluator.print_evaluation_results(results)
    
    # 5. 상세 결과 (선택)
    if 'all_results' in results:
        print(f"\n{'='*70}")
        print("📋 개별 평가 결과 샘플 (처음 5개)")
        print(f"{'='*70}")
        
        for i, result in enumerate(results['all_results'][:5], 1):
            print(f"\n[{i}] {result['deck_player']} (Rank {result['deck_rank']})")
            print(f"    Train: {result['train_size']}장 / Test: {result['test_size']}장")
            print(f"    DCR@10: {result['dcr@k']:.1%}")
            print(f"    Coverage: {result['coverage_rate']:.1%}")
            print(f"    Precision: {result['precision@k']:.3f} / Recall: {result['recall@k']:.3f}")
            print(f"    NDCG: {result['ndcg@k']:.3f}")


if __name__ == "__main__":
    main()