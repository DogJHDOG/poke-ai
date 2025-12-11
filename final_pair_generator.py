"""
optimized_pair_generator.py
메모리 효율적인 페어 생성기
"""

import json
import random
from typing import List, Dict, Iterator
from pathlib import Path
import numpy as np

def default_converter(o):
    if isinstance(o, np.integer):
        return int(o)
    raise TypeError

class OptimizedPairGenerator:
    """메모리 효율적인 페어 생성기 (제너레이터 패턴)"""
    
    def __init__(self, tournament_json_path: str):
        with open(tournament_json_path, 'r', encoding='utf-8') as f:
            self.tournament_data = json.load(f)
        
        # 카드 정보 있는 덱만 필터링
        self.valid_decks = [
            deck for deck in self.tournament_data 
            if deck.get('cards')
        ]
        
        print(f"✅ 유효한 덱: {len(self.valid_decks)}/{len(self.tournament_data)}개")
    
    

    def generate_pairs_streaming(
        self,
        ratios: List[float] = [0.5, 0.6, 0.7, 0.8],
        samples_per_ratio: int = 2,
        batch_size: int = 100
    ) -> Iterator[List[Dict]]:
        """
        배치 단위로 페어 생성 (메모리 효율적)
        
        Yields:
            batch_size 크기의 페어 리스트
        """
        batch = []
        pair_count = 0
        
        for deck_idx, deck_entry in enumerate(self.valid_decks):
            all_cards = self._extract_all_cards(deck_entry)
            
            if len(all_cards) < 10:
                continue
            
            # 각 비율별로 샘플 생성
            for ratio in ratios:
                for sample_idx in range(samples_per_ratio):
                    k = int(len(all_cards) * ratio)
                    user_cards = set(random.sample(list(all_cards), k))
                    
                    pair = {
                        'pair_id': f"deck{deck_idx}_r{ratio}_s{sample_idx}",
                        'user_cards': sorted(list(user_cards)),
                        'actual_needed_cards': sorted(list(all_cards - user_cards)),
                        'complete_deck': sorted(list(all_cards)),
                        'archetype': deck_entry['deck_name'],
                        'rank': int(deck_entry['rank']),
                        'completion_ratio': ratio
                    }
                    
                    batch.append(pair)
                    pair_count += 1
                    
                    # 배치 크기 도달 시 yield
                    if len(batch) >= batch_size:
                        yield batch
                        batch = []
        
        # 마지막 배치
        if batch:
            yield batch
        
        print(f"✅ 총 {pair_count}개 페어 생성 완료")
    
    
    def generate_and_save_optimized(
        self,
        output_path: str = 'test_pairs_large.json',
        max_pairs: int = None,
        ratios: List[float] = [0.6, 0.7, 0.8],  # 3개 비율만 사용
        samples_per_ratio: int = 2
    ):
        """
        메모리 효율적으로 대량 페어 생성 및 저장
        
        Args:
            output_path: 저장 경로
            max_pairs: 최대 페어 수 (None이면 전체)
            ratios: 사용할 완성도 비율
            samples_per_ratio: 비율당 샘플 수
        """
        print(f"\n{'='*70}")
        print(f"🚀 최적화된 페어 생성 시작")
        print(f"{'='*70}\n")
        print(f"예상 페어 수: {len(self.valid_decks) * len(ratios) * samples_per_ratio}개")
        
        all_pairs = []
        total_generated = 0
        
        for batch in self.generate_pairs_streaming(
            ratios=ratios,
            samples_per_ratio=samples_per_ratio,
            batch_size=100
        ):
            all_pairs.extend(batch)
            total_generated += len(batch)
            
            print(f"진행: {total_generated}개 페어 생성됨...", end='\r')
            
            # max_pairs 제한
            if max_pairs and total_generated >= max_pairs:
                all_pairs = all_pairs[:max_pairs]
                break
        
        # 통계 계산
        stats = self._calculate_stats(all_pairs)
        
        # 저장
        dataset = {
            'metadata': {
                'total_pairs': len(all_pairs),
                'total_source_decks': len(self.valid_decks),
                'ratios_used': ratios,
                'samples_per_ratio': samples_per_ratio
            },
            'statistics': stats,
            'pairs': all_pairs
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False, default=default_converter)
    
        file_size_mb = Path(output_path).stat().st_size / (1024 * 1024)
        
        print(f"\n\n✅ 저장 완료!")
        print(f"   - 파일: {output_path}")
        print(f"   - 페어 수: {len(all_pairs):,}개")
        print(f"   - 파일 크기: {file_size_mb:.2f} MB")
        
        return stats
    
    
    def _extract_all_cards(self, deck_entry: Dict) -> set:
        """덱에서 모든 카드 추출"""
        all_cards = set()
        for category in ['pokemon', 'trainers', 'energy']:
            cards = deck_entry['cards'].get(category, [])
            all_cards.update(card['name'] for card in cards)
        return all_cards
    
    
    def _calculate_stats(self, pairs: List[Dict]) -> Dict:
        """통계 계산"""
        
        completion_ratios = [p['completion_ratio'] for p in pairs]
        archetypes = [p['archetype'] for p in pairs]
        
        return {
            'total_pairs': len(pairs),
            'completion_ratio': {
                'mean': float(np.mean(completion_ratios)),
                'std': float(np.std(completion_ratios))
            },
            'unique_archetypes': len(set(archetypes)),
            'archetype_distribution': dict(zip(*np.unique(archetypes, return_counts=True)))
        }


# ============================================================
# 실행 스크립트
# ============================================================
if __name__ == "__main__":
    generator = OptimizedPairGenerator('final_merged_dataset.json')
    
    # 옵션 1: 전체 생성 (6,000개)
    # stats = generator.generate_and_save_optimized(
    #     output_path='test_pairs_full.json',
    #     ratios=[0.5, 0.6, 0.7, 0.8],
    #     samples_per_ratio=3
    # )
    
    # 옵션 2: 적당한 크기 (2,000개)
    stats = generator.generate_and_save_optimized(
        output_path='test_pairs_medium.json',
        max_pairs=2000,
        ratios=[0.6, 0.7, 0.8], 
        samples_per_ratio=2
    )
    
    print("\n📊 통계:")
    print(f"  - 완성도 평균: {stats['completion_ratio']['mean']:.1%}")
    print(f"  - 아키타입 수: {stats['unique_archetypes']}")