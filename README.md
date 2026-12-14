# KCSC 오프라인 컴파일러

[KCSC-pipeline](https://github.com/Hajiie/KCSC-pipeline)이 수집한 API 스냅샷을 Markdown과 원본 이미지로 바꿉니다. 절의 제목과 본문에서 바른 형태소 분석기로 일반명사·고유명사와 기술 약어를 색인하고, 절·표·그림·식 참조를 별도 JSON에 기록합니다.

색인어는 `bareun-baropy` 내장 서버에서 분석합니다. 본문을 형태소 분석 클라우드로 보내지 않습니다. 초기 모델 다운로드와 인증에 `BAREUN_API_KEY`가 필요합니다. 로컬에서는 `.env`의 `bareun_api_key`도 읽을 수 있습니다.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python compile_api.py --spool ../KCSC-pipeline/work/batch-01 --output ../KCSC/data --work work
```

API가 제공하는 순서와 번호를 보존합니다. 명백히 동일한 제목의 띄어쓰기를 정리하되, 구조나 표·이미지 수가 원문과 맞지 않으면 발행을 보류합니다. `work/last_run.json`과 판본별 `audit.json`에서 결과를 확인할 수 있습니다. 원본 스냅샷과 중간 파일은 발행하지 않습니다.

본문에 찍힌 번호와 제목이 API 정보와 일치하면 끝점, 인라인 태그, 이미지 자리표시자 때문에 발생한 차이는 보류하지 않습니다. 같은 순번은 한 제목과 그 직속 본문의 관계가 확인될 때만 정렬합니다. 앞뒤의 연속된 절 제목과 직전 본문의 소속이 확인되면, API가 제목으로 표시한 다른 절 인용문과 뒤따르는 식은 직전 절·항목의 본문으로 처리합니다. 표 바깥의 읽을 수 있는 문장은 순서대로 보존하되, 표 뒤에 단어 조각만 연달아 내려오는 경우는 해당 절과 API 순번 범위를 기록하고 보류합니다.

`--refresh-keywords`는 원래 발행한 판본과 API 응답이 일치할 때만 이전 색인어를 교체합니다. Markdown, 이미지, 참조관계, 절 코드는 변경하지 않습니다. 일치하지 않는 항목을 `data/_inventory/keyword_refresh.json`에서 확인할 수 있습니다.
