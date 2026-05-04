# LOG.md — 작업 이력

> 의사결정 과정과 실험 이력 기록. 날짜별 역순 (최신이 위).

---

## 2026-04-15 — 문서 통합 정리

- CONTEXT.md를 단일 진실 소스로 통합 (memory/plan 내용 반영)
- gallbladder 제외 확정 반영 (모든 md 파일)

---

## 2026-04-10 — 마커셋 확정 (5,405 windows)

### 의사결정 기록

1. **D (Tumor vs Normal tissue) 제외**:
   - TH에서 안 보이는 D-only 430개는 tissue-level 변화일 뿐, cfDNA dilution으로 사라짐
   - Normal tissue 소수 (ovarian 2, gastric 8, pancreas 10) → false positive 우려
   - MCED 목적은 cfDNA 기반 → TH가 직접적 분류력 지표

2. **TH hybrid 선택 방식 확정**:
   - TH∩E (탐지+분류 겸용): 1,754개 전부 포함
   - TH-only: 암종별 top-300 (score = |diff| × -log10(p)) → 786개 추가
   - 최종 TH = 2,540 islands

3. **|diff| threshold 0.05 → 0.20 상향**: 노이즈 제거, 유의마커 집중

### 완료 작업
- [x] Step 1.5: 3-group 방향성 분석 (18패턴 → 9패턴 keep, 10,941 islands)
- [x] D vs TH 겹침 분석 → D 제외 결정
- [x] Step2 스크립트 D→TH 교체
- [x] TH hybrid 선택 적용 → 5,405 windows 확정
- [x] Step2 실행 → `cpgi_cancer_tissue_marker_hg38.marker.tsv` 생성

---

## 2026-04-09 — AMF 계산 + 버그 수정 + Input_maker v3

### 버그: CpG island BED 컬럼 오프셋
- 원인: "CpG: 111" name 컬럼이 awk 공백 파서에서 2필드로 분리 → intersect 컬럼 밀림
- 증상: AMF median 0.92 (pct값을 meth로 착각)
- 해결: 3컬럼 BED (`cpgIslandExt_hg38_3col.bed`: chr, start, end만), awk `$8,$9` 사용
- 수정 후: Normal AMF median = **0.052** (정상, CpG island은 unmethylated)

### 완료 작업
- [x] xlsx 샘플 정보 rnd.v3.0 경로 업데이트 (761 tumor + 282 normal bedGraph 확인)
- [x] Step 1 ABC: Promoter / Vogelstein / Roadmap 마커 생성
- [x] Step 1 DE: 전체 32,038 CpG island AMF 계산 (버그 수정 후 재실행)
- [x] D: 10,272 islands, E: 10,362 islands
- [x] D/E volcano plot 12개 생성
- [x] Healthy cfDNA AMF 계산 (676 Train Healthy)
- [x] Input_maker v3 작성 (`scripts/Input_maker_9channel_each_Sample.v3.py`, argparse 기반)
- [x] Input_maker v3 스모크 테스트 통과 (1 sample × 1 marker → 9×70×1000 NPY)
- [x] 9채널 시각화 (`test_smoke/9channel_visualization.png`)

---

## 2026-04-08 — 프로젝트 설계 및 참조 데이터 수집

### 의사결정 기록

1. **암종 선택**: MCED 임상 우선순위 기준 6종
   - 포함: colon, lung, liver, gastric, ovarian, pancreas
   - 제외: screening 있는 암종 (breast-mammography, cervix-Pap, prostate-PSA 등)
   - gallbladder (n=97) 제외 — 샘플 수 부족, Roadmap 데이터 없음

2. **샘플 Split 컬럼**: `Split_F` 사용
   - Age=0, Stage=Unknown 샘플을 Validation으로 재배정한 필터링 버전

3. **마커 소스**:
   - Vogelstein 125개: 포함
   - OncoKB 전체 1,236개: 마커 선택에서 제외 (annotation용으로만)
   - Roadmap H3K4me3: 포함 (6 장기)
   - TCGA 450K: 사용하지 않음 (자체 tissue WGBS만 사용)

4. **CpG island BED**: UCSC cpgIslandExt 별도 다운로드 (hg38_CpG.bed는 CpG 사이트임)

5. **Roadmap 좌표**: hg19 → gene name 기반 매핑 또는 liftOver 필요

### 다운로드 완료

| 데이터 | 경로 | 상태 |
|---|---|---|
| UCSC hg38 CpG island | `resource/cpgi_marker_ref/cpgIslandExt_hg38.txt` | 32,038개 |
| Illumina 450K manifest | `resource/cpgi_marker_ref/illumina_450k_manifest.csv` | hg19, gene mapping용 |
| OncoKB cancer genes | `resource/cpgi_marker_ref/oncokb_cancer_genes.txt` | 1,236개 |
| Roadmap H3K4me3 | `resource/cpgi_marker_ref/roadmap_h3k4me3/` | 6 장기 |
