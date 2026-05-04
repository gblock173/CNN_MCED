# Project Context: 30.CpGI_MCED

> 새 채팅에서 `@CONTEXT.md` 첨부 후 시작하면 전체 맥락 파악 가능.
> 최종 업데이트: 2026-04-15

---

## 1. 프로젝트 목적

**CpG island promoter 기반 범용 MCED(Multi-Cancer Early Detection) 파이프라인 구축.**

기존 21.Colon_IsCancer_clean_NoVal의 H-MIL 파이프라인(BioResNet + H-MIL + GradCAM)을
CRC 특화 94유전자 마커 대신 **생물학적으로 정의된 CpG island promoter 패널**로 확장하여,
Nature Methods 핵심 주장 — *"패널만 바꾸면 다른 암종에도 재사용 가능"* — 을 실증.

**핵심 차이 (21번 프로젝트 대비)**:
- 마커셋: CRC 94유전자 7,971 windows → CpG island promoter **5,405 windows** (범용, 확정)
- 암종: CRC 단일 → MCED **6 암종** (colon, lung, liver, gastric, ovarian, pancreas)
- Task: Binary IsCancer → Binary + Multi-class + Subtype

---

## 2. 마커셋 설계 (확정)

### 최종 마커 카테고리

| Category | 설명 | Islands | 비고 |
|---|---|---|---|
| **B** | Vogelstein 125 genes promoter CpG island | 125 | GENCODE v48 TSS±2kb × CpG island |
| **C** | Roadmap H3K4me3 union 6 tissues | 2,724 | 장기별 active promoter |
| **TH** | Tumor vs Healthy cfDNA (hybrid 선택) | 2,540 | TH∩E 1,754 + TH-only top-300/cancer 786 |
| **E** | Tissue of Origin (\|diff\|>0.20 & p<0.01) | 1,953 | 암종 간 차등 메틸화 |
| **최종** | **(B ∪ TH ∪ E) OR C** | **5,405** | 1kb window 정규화 |

### 제외 결정
- **D (Tumor vs Normal tissue)**: cfDNA에서 분류력 없는 D-only 430개 배제. Normal tissue 소수 (ovarian 2, gastric 8, pancreas 10) → false positive 우려. MCED 목적은 cfDNA 기반이므로 TH가 직접적.
- **OncoKB 전체 리스트**: genomic(돌연변이) 기반 → methylation에 부적합. annotation용으로만 사용.
- **gallbladder**: 샘플 수 부족(97), Roadmap 데이터 없음 → 제외.

### TH hybrid 선택 로직
- TH∩E (탐지+분류 겸용): 1,754개 전부 포함
- TH-only: 암종별 top-300 (score = |diff| × -log10(p)) → 786개 추가
- pancreas도 300개 확보 (score 14.2~93.0)

### 마커셋 파이프라인 (완료)
```
UCSC hg38 CpG island (32,038)
  ∩ GENCODE hg38 TSS ±2kb → promoter CpG island
  → 3-group 방향성 분석 (Healthy cfDNA vs Tumor vs Normal tissue)
  → 9패턴 필터 (10,941 islands)
  → D/TH/E 유의성 검정 (|diff|>0.20 & p<0.01)
  → TH hybrid 선택 + B + C + E 합집합
  → 1kb window 정규화
  → cpgi_cancer_tissue_marker_hg38.marker.tsv (5,405 windows)
```

---

## 3. 샘플 계획

**데이터 소스**: `/imbdx/rnd/ALScreen/dev/yjkim/resource/sample_info/15Cancer_sample_information_2603_ARPA_260407.xlsx`
- Sheet: `15Cancer_ARPA`, 컬럼: `Split_F` 사용 (Split 아님)
- BAM 경로: rnd.v3.0 기준, 6개 누락 샘플은 000000_MERGE batch로 해결

### cfDNA 샘플 (Split_F Train/Test, Validation 제외)

| CancerType | Train | Test | Total | MCED 이유 |
|---|---|---|---|---|
| healthy | 680 | 339 | 1,019 | — |
| colon | 171 | 87 | 258 | 기준 참조 |
| lung | 161 | 80 | 241 | 사망률 1위 |
| liver | 128 | 63 | 191 | 조기 발견 어려움 |
| gastric | 103 | 52 | 155 | 한국 높은 발생률 |
| ovarian | 103 | 52 | 155 | screening 없음 |
| pancreas | 94 | 47 | 141 | 5년 생존율 ~12% |
| **합계** | **1,440** | **720** | **2,160** | |

### Tissue 샘플 (마커 선택용, 학습에는 미사용)
- TumorTissue: 761개 (colon 148, lung 102, liver 43, gastric 59, ovarian 37, pancreas 45 + 기타)
- NormalTissue: 282개 (colon 101, lung 38, liver 32, gastric 8, ovarian 2, pancreas 10)

### 서브타입
- Gastric: Tubular(60) vs Signet ring(28) — CDH1/MLH1 attention 검증 기대

---

## 4. 실험 설계 (Hierarchical Classification)

### Task 1: Binary IsCancer (6 암종 각각 vs healthy)
- `hmil_cpgi_colon`, `hmil_cpgi_lung`, `hmil_cpgi_liver`, `hmil_cpgi_gastric`, `hmil_cpgi_ovarian`, `hmil_cpgi_pancreas`
- 기존 CRC 특화 패널 0.947 대비 범용 패널 성능 비교
- Attention: Cancer marker regions (TH 카테고리)

### Task 2: 6-class Cancer Type (Tumor only)
- 6 암종 tumor만 → 6-class softmax (healthy 제외)
- Attention top genes가 암종별 알려진 조직 특이적 마커와 일치하는지
- Attention: Tissue of origin regions (E 카테고리)
- Task 1 + Task 2 = MCED pipeline ("암 여부 판별 → 조직 기원 분류")

### Task 3: Gastric Subtype
- Tubular(60) vs Signet ring(28), 5-fold CV (샘플 수 제한)
- 기대: CDH1(Signet ring), MLH1(Tubular-MSI) attention 상승

---

## 5. 진행 현황

### 완료 (2026-04-08 ~ 04-10)
- [x] 프로젝트 설계 및 참조 데이터 수집
- [x] xlsx 샘플 정보 rnd.v3.0 경로 업데이트 (761 tumor + 282 normal bedGraph 확인)
- [x] Step 1 ABC: Promoter / Vogelstein / Roadmap 마커 생성
- [x] Step 1 DE: 전체 32,038 CpG island AMF 계산 (컬럼 오프셋 버그 수정 후 재실행)
- [x] AMF 분포 검증: Normal CpG island median AMF = 0.052 (정상)
- [x] D/E volcano plot 12개 생성
- [x] Healthy cfDNA AMF 계산 (676 Train)
- [x] Step 1.5: 3-group 방향성 분석 → 9패턴 필터 (10,941 islands)
- [x] D vs TH 겹침 분석 → D 제외 결정, TH 기반으로 전환
- [x] TH hybrid 선택 (TH∩E + top-300/cancer) → 5,405 windows 확정
- [x] Step 2: 마커셋 병합 → `cpgi_cancer_tissue_marker_hg38.marker.tsv` 생성
- [x] Input_maker v3 작성 (argparse 기반) + 스모크 테스트 통과 (9×70×1000 NPY)
- [x] 9채널 시각화 (`test_smoke/9channel_visualization.png`)

### 남은 TODO (순서대로)
- [ ] **Pilot test**: 10 samples × subset markers → end-to-end 검증
- [ ] **전체 h5 생성**: ~2,160 samples (12-24시간 예상)
- [ ] **H-MIL 모델 적응**: model.py, train_hmil_v2.py, dataloader → 30.CpGI_MCED용 수정
- [ ] **Task 1 학습**: Binary IsCancer × 6 암종
- [ ] **Task 2 학습**: 6-class Cancer Type
- [ ] **Task 3 학습**: Gastric Subtype (5-fold CV)
- [ ] **해석**: Attention top genes × known marker overlap, GradCAM

---

## 6. 핵심 버그/수정 이력

1. **CpG island BED 컬럼 오프셋 (04-09 해결)**: "CpG: 111" name이 awk에서 2필드로 분리 → 3col BED로 해결. 수정 후 Normal AMF median = 0.052.
2. **cpgi_name 비고유**: (chr, start, end) 튜플을 unique key로 사용.

---

## 7. 주요 경로

| 항목 | 경로 |
|---|---|
| 프로젝트 루트 | `/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED/` |
| 스크립트 | `scripts/` |
| 마커 리소스 | `resource/marker_ref_processed/` |
| 최종 마커 TSV | `cpgi_cancer_tissue_marker_hg38.marker.tsv` |
| CpG island 원본 | `.../resource/cpgi_marker_ref/` |
| Roadmap H3K4me3 per-organ | `/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/resource/cpgi_marker_ref/roadmap_h3k4me3/` (6 narrowPeak files: E066 liver, E075 colon, E094 gastric, E096 lung, E097 ovary, E098 pancreas) |
| GENCODE GTF | `/imbdx/rnd/resources/gtf/hg38/gencode.v48.annotation.gtf.gz` |
| 샘플 정보 xlsx | `data/15Cancer_sample_information_2603_ARPA_260407.xlsx` |
| 기존 CRC 마커 | `.../20.Colon_CNN_All_marker_genes/Marker/CRC.251231.marker.tsv` (94유전자, 7,971 windows) |
| BioResNet 코드 | `.../20.Colon_CNN_All_marker_genes/Code/model.py` |
| Input_maker v3 | `scripts/Input_maker_9channel_each_Sample.v3.py` |
| hg38 reference | `/imbdx/rnd/reference/GRCh38/Homo_sapiens_assembly38.MaskV1.fasta` |
| Python 환경 | `gpu_jyj` — `/imbdx/user/jyj/miniconda3/envs/gpu_jyj/bin/python` |

---

## 8. 기존 프로젝트 연결

- **21.Colon_IsCancer_clean_NoVal**: CRC 전용 H-MIL 파이프라인 (AUC 0.947). 코드/모델 구조/해석 방법론 공유.
- **20.Colon_CNN_All_marker_genes**: BioResNet 코드, Input_maker v2, 마커 파일 원본.
