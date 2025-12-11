"""
fast_evaluator.py
빠른 평가를 위한 최적화 버전
"""

import json
import numpy as np
from typing import List, Dict, Set
from collections import defaultdict
from tqdm import tqdm  # 진행률 표시
from recommander import DeckCompletionRecommender

class FastEvaluator:
    """최적화된 평가기"""
    
    def __init__(self, recommender, test_pairs_path: str):
        self.recommender = recommender
        
        with open(test_pairs_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
            self.test_pairs = dataset['pairs']
        
        print(f"✅ 테스트 데이터: {len(self.test_pairs)}개 페어")
    
    
    def evaluate_batch(
        self,
        pairs: List[Dict],
        k_values: List[int] = [10]
    ) -> Dict:
        """
        배치 평가 (진행률 표시)
        
        Args:
            pairs: 평가할 페어 리스트
            k_values: 평가할 K 값 (기본값: 10만 사용)
        
        Returns:
            평가 결과
        """
        metrics = defaultdict(lambda: defaultdict(list))
        failed = []
        
        # tqdm으로 진행률 표시
        for pair in tqdm(pairs, desc="평가 진행"):
            try:
                user_cards = set(pair['user_cards'])
                actual_needed = set(pair['actual_needed_cards'])
                
                # 추천 생성
                recs = self.recommender.recommend(
                    user_cards=user_cards,
                    target_archetype=pair['archetype'],
                    top_k=max(k_values),
                    auto_detect=False
                )
                
                # 메트릭 계산
                for k in k_values:
                    rec_k = set(card for card, _, _ in recs[:k])
                    
                    precision = len(rec_k & actual_needed) / k
                    recall = len(rec_k & actual_needed) / len(actual_needed) if actual_needed else 0
                    
                    metrics[k]['precision'].append(precision)
                    metrics[k]['recall'].append(recall)
                    
            except Exception as e:
                failed.append({'id': pair['pair_id'], 'error': str(e)})
        
        # 평균 계산
        results = {}
        for k, metric_dict in metrics.items():
            results[f'@{k}'] = {
                name: {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
                for name, values in metric_dict.items()
            }
        
        results['summary'] = {
            'total': len(pairs),
            'failed': len(failed),
            'success_rate': (len(pairs) - len(failed)) / len(pairs)
        }
        
        return results
    
    
    def quick_evaluation(
        self,
        sample_size: int = 200,
        k: int = 10
    ) -> Dict:
        """
        빠른 평가 (샘플링)
        
        Args:
            sample_size: 평가할 샘플 수
            k: 평가 K 값
        
        Returns:
            평가 결과
        """
        import random
        
        sample = random.sample(self.test_pairs, min(sample_size, len(self.test_pairs)))
        
        print(f"\n🚀 빠른 평가 시작 (샘플: {len(sample)}개)")
        
        results = self.evaluate_batch(sample, k_values=[k])
        
        return results


# ============================================================
# 실행 스크립트
# ============================================================
if __name__ == "__main__":

    # 추천기 초기화
    recommender = DeckCompletionRecommender('final_merged_dataset.json')
    
    # 평가기 초기화
    evaluator = FastEvaluator(
        recommender=recommender,
        test_pairs_path='test_pairs_medium.json'
    )
    

    quick_results = evaluator.quick_evaluation(sample_size=2000, k=10)
    
    print(f"\n📊 빠른 평가 결과:")
    print(f"Precision@10: {quick_results['@10']['precision']['mean']:.2%} ± {quick_results['@10']['precision']['std']:.2%}")
    print(f"Recall@10: {quick_results['@10']['recall']['mean']:.2%} ± {quick_results['@10']['recall']['std']:.2%}")
    