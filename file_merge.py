import json
import os

def merge_two_datasets(file_a, file_b, output_file):
    """
    두 개의 JSON 리스트 파일을 읽어서 하나로 병합합니다.
    중복된 덱(ID나 URL 기준)이 있다면 하나만 남깁니다.
    """
    
    # 1. 파일 읽기
    data_a = []
    data_b = []
    
    if os.path.exists(file_a):
        with open(file_a, 'r', encoding='utf-8') as f:
            data_a = json.load(f)
            print(f"📖 '{file_a}' 로드 완료: {len(data_a)}개 항목")
    else:
        print(f"⚠️ 경고: '{file_a}' 파일이 없습니다.")

    if os.path.exists(file_b):
        with open(file_b, 'r', encoding='utf-8') as f:
            data_b = json.load(f)
            print(f"📖 '{file_b}' 로드 완료: {len(data_b)}개 항목")
    else:
        print(f"⚠️ 경고: '{file_b}' 파일이 없습니다.")

    # 2. 병합 및 중복 제거
    # 딕셔너리를 사용하여 ID(또는 URL)를 키로 저장하면 자동으로 중복이 제거됩니다.
    merged_dict = {}
    
    # 두 리스트를 합침 (순서: A -> B)
    # 나중에 들어온 파일(B)의 데이터가 덮어씌워지는 구조입니다.
    # 상세 정보가 있는 파일(Charizard Decks)을 나중에 병합하는 것이 좋습니다.
    combined_list = data_a + data_b
    
    duplicates = 0
    
    for item in combined_list:
        # 고유 식별자 찾기 (id가 있으면 id, 없으면 list_url 사용)
        unique_key = None
        
        if 'id' in item:
            unique_key = str(item['id'])
        elif 'list_url' in item and item['list_url']:
            unique_key = item['list_url']
        elif 'url' in item:
            unique_key = item['url']
            
        if unique_key:
            if unique_key in merged_dict:
                duplicates += 1
            # 딕셔너리에 저장 (이미 있으면 덮어씀, 없으면 추가)
            merged_dict[unique_key] = item
        else:
            # 식별자가 아예 없는 항목은 그냥 리스트에 추가하고 싶다면 별도 처리 필요하지만,
            # 현재 데이터 구조상 무시하거나 임시 키를 줄 수 있습니다.
            # 여기서는 편의상 "unknown_{index}"로 처리하지 않고 그냥 추가합니다.
            pass

    # 딕셔너리의 값들만 다시 리스트로 변환
    final_data = list(merged_dict.values())

    # 3. 저장
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(final_data, f, ensure_ascii=False, indent=2)
            
        print("-" * 50)
        print(f"✅ 최종 병합 완료!")
        print(f"파일 A 데이터: {len(data_a)}개")
        print(f"파일 B 데이터: {len(data_b)}개")
        print(f"중복 제거됨: {duplicates}개")
        print(f"최종 데이터 개수: {len(final_data)}개")
        print(f"저장 위치: {output_file}")
        
    except Exception as e:
        print(f"❌ 저장 중 오류 발생: {e}")

if __name__ == "__main__":
    # 파일 이름 설정 (경로가 다르면 경로까지 적어주세요)
    FILE_1 = "final_dataset.json" # 전체 토너먼트 데이터
    FILE_2 = "tournament_546_detailed_20251209_162707.json"    # 추가로 수집한 상세 덱 데이터
    
    OUTPUT_FILE = "final_merged_dataset.json"        # 최종 결과 파일명
    
    merge_two_datasets(FILE_1, FILE_2, OUTPUT_FILE)