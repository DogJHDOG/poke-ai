from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
from datetime import datetime
import time
import os

# --- 1. Selenium 설정 및 데이터 추출 함수 ---
def get_driver():
    chrome_options = Options()
    # chrome_options.add_argument("--headless")  # 디버깅을 위해 주석 처리 (안정화되면 주석 해제)
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option('useAutomationExtension', False)

    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    return driver

def scrape_data_for_product(driver, product_id, product_name):
    # R 접두사가 필요한지 확인 (일반적으로 카드는 원본 ID 그대로 쓰거나 R을 붙임. URL 패턴에 따름)
    # PriceCharting Compare URL 포맷: uids=ID,ID,ID&conditions=8,95,10
    # 여기서는 CSV에서 추출한 ID를 그대로 사용한다고 가정하되, 필요시 'R' 접두사 추가 로직 확인 필요.
    # 예시 URL 패턴에 R이 붙어있으므로 안전하게 처리.
    
    uid_str = f"R{product_id}" if not str(product_id).startswith('R') else product_id
    
    # URL 생성 (Grade 8, 9.5, 10 요청)
    target_url = f"https://www.pricecharting.com/compare?uids={uid_str},{uid_str},{uid_str}&conditions=8,95,10"
    
    print(f"[{product_name}] 접속 중: {target_url}")
    
    try:
        driver.get(target_url)
        time.sleep(3) # 로딩 대기 (너무 빠르면 차단될 수 있음)

        # 자바스크립트 변수 추출
        vgpc_data = driver.execute_script("return window.VGPC || null;")

        if not vgpc_data or 'compare_data' not in vgpc_data:
            print(f"  -> 데이터 없음 또는 로드 실패")
            return []

        compare_data = vgpc_data['compare_data']
        # label_data는 'one', 'two', 'zero' 키를 가지고 있음
        # conditions=8,95,10 순서대로 zero, two, one에 매핑될 가능성이 높음 (PriceCharting 내부 로직)
        # 하지만 확실하지 않으므로 label_data 텍스트를 파싱하는 것이 안전함.
        label_data = vgpc_data.get('label_data', {})

        extracted_rows = []

        for key, values in compare_data.items():
            if not values: continue
            
            # Label 이름 가져오기 (예: "Grade 10 | Charizard...")
            full_label = label_data.get(key, key)
            
            # 등급만 간단히 추출 (선택 사항)
            grade_type = "Unknown"
            if "Grade 8" in full_label: grade_type = "Grade 8"
            elif "Grade 9.5" in full_label: grade_type = "Grade 9.5"
            elif "Grade 10" in full_label: grade_type = "Grade 10"
            else: grade_type = full_label # 파싱 실패 시 전체 이름 사용

            for item in values:
                if len(item) < 2: continue
                timestamp_ms = item[0]
                price = item[1]
                
                dt_str = datetime.fromtimestamp(timestamp_ms / 1000).strftime('%Y-%m-%d')
                
                extracted_rows.append({
                    'Product ID': product_id,
                    'Product Name': product_name,
                    'Grade': grade_type,
                    'Date': dt_str,
                    'Price': price
                })
        
        print(f"  -> {len(extracted_rows)}개 데이터 확보")
        return extracted_rows

    except Exception as e:
        print(f"  -> 오류 발생: {e}")
        return []

# --- 2. 메인 실행 로직 ---
def main():
    # 1. 제품 리스트 로드 (이전 단계에서 저장한 파일)
    csv_file_path = 'pokemon_products.csv' 
    
    if not os.path.exists(csv_file_path):
        print(f"오류: '{csv_file_path}' 파일이 없습니다. 먼저 제품 리스트 크롤링을 수행하세요.")
        return

    products_df = pd.read_csv(csv_file_path)
    
    # 테스트를 위해 처음 3개만 실행하려면 아래 주석 해제
    # products_df = products_df.head(3) 

    print(f"총 {len(products_df)}개의 제품에 대해 크롤링을 시작합니다.")

    driver = get_driver()
    all_pricing_data = []

    try:
        for index, row in products_df.iterrows():
            p_id = row['Product ID']
            p_name = row['Name']
            
            # 데이터 수집
            rows = scrape_data_for_product(driver, p_id, p_name)
            all_pricing_data.extend(rows)
            
            # 서버 부하 방지를 위한 대기 (필수)
            time.sleep(2) 
            
            # 중간 저장 (데이터가 많을 경우 대비)
            if index > 0 and index % 10 == 0:
                print(f"... 현재 {index}개 제품 완료. 중간 저장 중 ...")
                temp_df = pd.DataFrame(all_pricing_data)
                temp_df.to_csv('price_history_temp.csv', index=False, encoding='utf-8-sig')

    except KeyboardInterrupt:
        print("\n사용자에 의해 중단되었습니다.")
    finally:
        driver.quit()

    # 3. 최종 결과 저장
    if all_pricing_data:
        final_df = pd.DataFrame(all_pricing_data)
        
        # 보기 좋게 정렬
        final_df = final_df.sort_values(by=['Product Name', 'Grade', 'Date'])
        
        filename = 'pokemon_price_history_full.csv'
        final_df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\n크롤링 완료! '{filename}' 파일에 저장되었습니다.")
        print(final_df.head())
    else:
        print("\n수집된 데이터가 없습니다.")

if __name__ == "__main__":
    main()