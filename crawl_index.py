from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
import time

def scrape_product_list(url):
    # 1. 브라우저 옵션 설정 (탐지 회피)
    chrome_options = Options()
    # chrome_options.add_argument("--headless") # 백그라운드 실행 시 주석 해제
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option('useAutomationExtension', False)

    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)

    # 탐지 우회 설정
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")

    products_data = []

    try:
        print("페이지 접속 중...")
        driver.get(url)

        # 2. 테이블 행(tr)이 로드될 때까지 대기 (최대 10초)
        # data-product 속성을 가진 tr 태그가 나타날 때까지 기다립니다.
        WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "tr[data-product]"))
        )
        
        # 페이지 로딩 안정화를 위해 잠시 대기
        time.sleep(2)

        # 3. 모든 타겟 행(tr) 찾기
        rows = driver.find_elements(By.CSS_SELECTOR, "tr[data-product]")
        print(f"발견된 항목 수: {len(rows)}")

        # 4. 각 행을 순회하며 정보 추출
        for row in rows:
            try:
                # A. Product ID 추출 (data-product 속성값)
                product_id = row.get_attribute("data-product")

                # B. 이름 추출 (td.title 내부의 a 태그 텍스트)
                # .//는 현재 row 요소 내부에서 찾는다는 의미입니다.
                title_element = row.find_element(By.CSS_SELECTOR, "td.title a")
                product_name = title_element.text.strip()

                # 데이터 저장
                products_data.append({
                    'Product ID': product_id,
                    'Name': product_name
                })
                
                # 디버깅용 출력 (너무 많으면 주석 처리하세요)
                # print(f"ID: {product_id} | Name: {product_name}")

            except Exception as e:
                print(f"행 데이터 추출 중 오류 발생: {e}")
                continue

        # 5. 데이터프레임 변환 및 반환
        df = pd.DataFrame(products_data)
        return df

    except Exception as e:
        print(f"스크립트 실행 중 치명적 오류: {e}")
        return None
    finally:
        driver.quit()

# --- 실행부 ---
# 예시 URL: 포켓몬 카드 리스트 페이지 (검색 결과 혹은 카테고리 페이지)
# 실제 크롤링하려는 페이지 URL을 입력하세요.
target_url = "https://www.pricecharting.com/search-products?type=prices&q=Charizard&go=Go" 

df = scrape_product_list(target_url)

if df is not None and not df.empty:
    print("\n=== 크롤링 완료 ===")
    print(df.head()) # 상위 5개 출력
    print(f"\n총 {len(df)}개의 데이터를 수집했습니다.")
    
    # CSV 파일로 저장
    df.to_csv("pokemon_products.csv", index=False, encoding="utf-8-sig")
    # print("pokemon_products.csv 파일로 저장되었습니다.")
else:
    print("데이터를 찾지 못했습니다.")