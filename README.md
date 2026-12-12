# KCSC 오프라인 컴파일러

[KCSC-pipeline](https://github.com/Hajiie/KCSC-pipeline)이 수집한 API 스냅샷을 Markdown과 원본 이미지로 바꿉니다. 절마다 색인어를 만들고 절·표·그림·식 참조를 별도 JSON에 기록합니다. 네트워크나 API 키가 필요하지 않습니다.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python compile_api.py --spool ../KCSC-pipeline/work/batch-01 --output ../KCSC/data --work work
```

API가 제공하는 순서와 번호를 보존합니다. 명백히 동일한 제목의 띄어쓰기를 정리하되, 구조나 표·이미지 수가 원문과 맞지 않으면 발행을 보류합니다. `work/last_run.json`과 판본별 `audit.json`에서 결과를 확인할 수 있습니다. 원본 스냅샷과 중간 파일은 발행하지 않습니다.
