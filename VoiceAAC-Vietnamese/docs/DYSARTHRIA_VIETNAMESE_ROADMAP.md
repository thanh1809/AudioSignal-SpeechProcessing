# Lộ trình xây dựng giọng tổng hợp tiếng Việt cá nhân hóa cho người rối loạn lời nói

> Tài liệu bàn giao cho người cùng phát triển VoiceAAC Vietnamese. Tài liệu mô tả mục tiêu, nguồn WAV, hướng chọn model, kiến trúc thử nghiệm, tiêu chí đánh giá và các đầu việc đề xuất. Các pipeline nêu ở đây là kế hoạch; chưa được xem là tính năng đã có trong ứng dụng.

## 1. Tóm tắt yêu cầu

### Đầu vào

1. Một WAV tham chiếu của người dùng, dự kiến là người có rối loạn lời nói.
2. Một đoạn văn bản tiếng Việt do người dùng nhập.

### Đầu ra mong muốn

Một file WAV tiếng Việt:

- Nói đầy đủ nội dung văn bản đã nhập, đúng thứ tự và không tự ý bỏ câu.
- Dễ hiểu hơn lời nói hiện tại của người dùng.
- Giữ được những đặc điểm nhận dạng giọng có thể giữ được, chẳng hạn âm sắc, cao độ, giọng vùng miền hoặc nhịp điệu mà người dùng muốn giữ.
- Có thể tải xuống và phát lại trong giao diện AAC.

### Cách hiểu mục tiêu

Đây là **tổng hợp tiếng nói cá nhân hóa có mục tiêu tăng độ dễ hiểu**. Hệ thống không chỉ làm sạch WAV đầu vào. Nó tạo một WAV mới từ văn bản đã biết, dùng WAV tham chiếu để ước lượng đặc điểm giọng người nói.

Mục tiêu không phải tái tạo nguyên vẹn cách phát âm khó nghe. Mục tiêu là giữ các nét giọng người dùng mong muốn, đồng thời phát âm nội dung văn bản rõ hơn. Kết quả vẫn cần được người dùng và người quen đánh giá; độ giống giọng và độ rõ là hai tiêu chí riêng.

Trong tài liệu này, “rối loạn lời nói” tạm được hiểu là **dysarthria / rối loạn vận động lời nói**, phù hợp với corpus và các bài nghiên cứu được dẫn. Nói lắp, mất ngôn ngữ, rối loạn âm vị hoặc các dạng khác có thể cần dữ liệu và cách xử lý khác. Nếu nhóm biết tình trạng mục tiêu khác dysarthria, cần cập nhật giả định này trước khi thu dữ liệu.

## 2. Tình trạng hiện tại của repo

Repo hiện tại đã có:

- Ứng dụng FastAPI và giao diện web local.
- Nhận văn bản tiếng Việt, WAV tham chiếu, tạo và trả WAV.
- V-TTS pretrained adapter cho giọng preset và chế độ tham chiếu/zero-shot clone.
- CLI, cấu hình `.env`, kiểm tra đầu vào WAV, giới hạn kích thước văn bản và upload.
- Thiết kế mặc định chạy local, không lưu lịch sử hội thoại hoặc lưu WAV đầu vào vào kho dữ liệu ứng dụng.

Các file tham khảo trong repo:

- `src/voiceaac_vi/engine.py`: adapter và gọi model hiện có.
- `src/voiceaac_vi/api.py`: API nhận yêu cầu và trả file WAV.
- `src/voiceaac_vi/audio.py`: kiểm tra WAV tham chiếu.
- `src/voiceaac_vi/static/`: giao diện web.
- `docs/ARCHITECTURE.md`: kiến trúc hiện tại.
- `docs/EVALUATION_PROTOCOL.md`: đề xuất đánh giá hiện tại.
- `docs/MODEL_CARD.md`: model card hiện tại.
- `docs/PAPER_REVIEW.md`: tóm tắt bài báo gốc về giọng tổng hợp cá nhân hóa.

### Giới hạn quan trọng của tính năng hiện tại

V-TTS hiện tại là **baseline clone giọng tổng quát**, không phải model được chứng minh là có thể tách đặc điểm giọng khỏi lỗi phát âm dysarthria. Một WAV tham chiếu khó nghe có thể khiến model lấy nhầm hoặc giữ lại đặc trưng phát âm không mong muốn. Có thể dùng nó để so sánh, nhưng chưa được tuyên bố rằng nó đã giải quyết mục tiêu “giọng người dùng nhưng rõ toàn bộ văn bản”.

Các giọng preset hiện tại là giọng tổng hợp có sẵn, không phải giọng của người bị rối loạn lời nói và không đại diện cho giọng cá nhân của người dùng.

## 3. Nguồn WAV

### 3.1. Dùng TORGO để thử pipeline

[TORGO](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html) là corpus tiếng Anh có âm thanh và bản chép lời, gồm người nói bị dysarthria do các tình trạng như bại não hoặc ALS cùng nhóm đối chứng. Trang chính thức mô tả WAV là RIFF PCM 16-bit, mono, 16 kHz; bản chép lời nằm trong các thư mục `prompts/`. Các gói có người bị dysarthria gồm `F.tar.bz2` và `M.tar.bz2`; toàn bộ các gói được liệt kê khoảng 18 GB sau giải nén. TORGO cho phép sử dụng miễn phí cho mục đích học thuật phi lợi nhuận, kèm yêu cầu trích dẫn bài báo liên quan. Kiểm tra điều kiện hiện hành trên trang nguồn trước khi tải hoặc chia sẻ dữ liệu. [Nguồn chính thức TORGO](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html)

**TORGO chỉ phù hợp để xác nhận các bước xử lý âm thanh/model trong tiếng Anh.** Nó không chứng minh được rằng model sẽ phát âm tiếng Việt tốt, rằng model hiểu giọng vùng miền Việt Nam, hoặc rằng giọng tổng hợp giống một người Việt cụ thể.

Gợi ý dùng TORGO cho thử nghiệm kỹ thuật:

1. Chọn một người nói dysarthria và một vài WAV ngắn có chất lượng thu âm dùng được.
2. Đọc bản chép lời tương ứng trong `prompts/` để biết nội dung gốc.
3. Chọn riêng WAV làm tham chiếu; không dùng cùng một câu làm toàn bộ nội dung tham chiếu và toàn bộ nội dung đánh giá.
4. Nếu chạy TTS/VC tiếng Anh, tổng hợp câu tiếng Anh rồi kiểm tra xem pipeline có tạo WAV đầu ra và có giữ nội dung không.
5. Ghi rõ trong báo cáo rằng đây là thử nghiệm tiếng Anh trên TORGO, không phải kết quả tiếng Việt.

Không commit corpus, file WAV của người tham gia, bản chép lời cá nhân hoặc WAV đầu ra vào Git. Giữ dữ liệu trong vị trí local bị loại khỏi source control.

### 3.2. UA-Speech: lựa chọn nghiên cứu có điều kiện truy cập

[UA-Speech](https://speechtechnology.web.illinois.edu/uaspeech/) là corpus tiếng Anh khác. Trang chính thức hiện ghi dữ liệu gồm 16 người nói dysarthria còn khả dụng. Dữ liệu chỉ cấp cho nhà nghiên cứu tại phòng lab học thuật hoặc cơ quan chính phủ; không dùng thương mại, phải bảo vệ dữ liệu và không được phát tán lại. Muốn xin dữ liệu phải liên hệ đơn vị quản lý và cung cấp thông tin tổ chức, mục đích dùng, email tổ chức và thời gian cần truy cập. Do đó, không nên xem UA-Speech là nguồn tải tự do cho dự án cá nhân. [Điều kiện truy cập UA-Speech](https://speechtechnology.web.illinois.edu/uaspeech/)

### 3.3. WAV tiếng Việt: cần thu có đồng ý

Trong các nguồn công khai đã rà soát khi soạn tài liệu này, nhóm chưa xác minh được một corpus WAV dysarthria tiếng Việt có bản chép lời, giấy phép rõ ràng và phù hợp trực tiếp cho tổng hợp giọng. Vì mục tiêu cuối là tiếng Việt, nhóm nên tìm người tham gia nói tiếng Việt và thu một pilot riêng với sự đồng ý của người nói hoặc người đại diện phù hợp.

Đề xuất quy trình pilot:

1. Giải thích ngắn mục đích: thử tạo tiếng nói tổng hợp từ văn bản, dùng WAV để ước lượng nét giọng; không chẩn đoán bệnh và không thay thế tư vấn chuyên môn.
2. Xin đồng ý rõ ràng về ghi âm, xử lý, nơi lưu, ai được nghe, thời gian lưu và việc có/không dùng cho báo cáo hoặc demo.
3. Thu ở phòng yên tĩnh, đặt micro cố định, giữ khoảng cách và âm lượng ổn định. Lưu file WAV gốc, không chỉ lưu file đã lọc nhiễu.
4. Cho người tham gia nghỉ bất cứ lúc nào; không ép đọc câu dài hoặc câu gây mệt.
5. Dùng một nhóm câu ngắn đa dạng âm đầu, nguyên âm, thanh điệu và cấu trúc tiếng Việt. Ghi lại đúng văn bản mục tiêu của từng câu.
6. Chia dữ liệu thành phần tham chiếu và phần câu giữ lại để đánh giá. Model không được dùng transcript của câu đánh giá làm reference input trừ khi đúng thiết kế sản phẩm.
7. Thu bổ sung câu tự nhiên nếu người tham gia thoải mái, nhưng không trộn câu tự nhiên thiếu transcript vào tập đánh giá có ground truth.
8. Đặt mã người tham gia ngẫu nhiên như `vi_pilot_001`; không đưa tên, địa chỉ, chẩn đoán hoặc thông tin nhận dạng vào tên file.

Một pilot nhỏ có thể bắt đầu với một người tham gia để kiểm tra UX và pipeline. Một người không đủ để kết luận model dùng được cho mọi người hoặc mọi mức độ dysarthria.

### 3.4. Manifest dữ liệu đề xuất

Tạo file metadata local dạng CSV/JSONL. Không đưa thông tin định danh trực tiếp vào manifest.

| Trường | Ý nghĩa |
|---|---|
| `speaker_id` | Mã giả danh, ví dụ `vi_pilot_001` |
| `clip_id` | Mã câu/clip không chứa tên thật |
| `wav_path` | Đường dẫn local tương đối, không phải URL công khai |
| `transcript` | Văn bản câu được đọc, chỉ lưu khi đã được đồng ý |
| `language` | Ví dụ `vi-VN` hoặc `en` |
| `split` | `reference`, `validation` hoặc `test` |
| `recording_notes` | Mô tả kỹ thuật cần thiết, không ghi chẩn đoán nhạy cảm nếu không cần |
| `consent_id` | Mã trỏ tới giấy/biên bản đồng ý được giữ riêng và bảo vệ |
| `source_license` | Điều kiện sử dụng nguồn nếu là corpus công khai |

## 4. Các hướng model

### Hướng A — giữ V-TTS làm baseline

**Luồng:**

```text
WAV tham chiếu + văn bản tiếng Việt
                  ↓
             V-TTS hiện tại
                  ↓
               WAV output
```

**Mục đích:** có hệ thống đối chứng nhanh để biết model hiện tại làm được gì với WAV dysarthria.

**Ưu điểm:** đã có adapter và app; ít thay đổi hạ tầng.

**Rủi ro/giới hạn:** V-TTS không được tài liệu hiện tại xác nhận là dysarthria-aware. Model có thể không lấy đúng nét nhận dạng từ WAV suy giảm, hoặc tạo đầu ra còn giữ lỗi phát âm. Không dùng kết quả của một vài câu để quảng bá hiệu quả chung.

Kiểm tra giấy phép upstream và model weights trước khi dùng ngoài mục đích học tập. README hiện ghi upstream V-TTS yêu cầu CC BY-NC 4.0; không mặc định được phép dùng thương mại.

### Hướng B — thử nghiệm ưu tiên: TTS tiếng Việt rõ rồi voice conversion

**Luồng:**

```text
Văn bản tiếng Việt
        ↓
TTS tiếng Việt pretrained, giọng phát âm rõ
        ↓ waveform nguồn rõ
Voice conversion tiếng Việt, WAV tham chiếu làm giọng đích
        ↓
WAV tổng hợp mang một số nét giọng người dùng
```

Đây là hướng nên thử trước khi đầu tư huấn luyện model riêng, vì TTS nguồn đã biết chính xác văn bản cần nói. Bước voice conversion (VC) cố đổi màu giọng người nói nhưng giữ nội dung lời nói từ TTS nguồn.

Twinkle-VC là một ứng viên VC tiếng Việt được công bố trong bài tại VLSP 2025. Đây là nghiên cứu voice conversion zero-shot cho tiếng Việt; bài báo không đồng nghĩa với việc đã có checkpoint, giấy phép và quy trình inference dùng được ngay trong app. Trước khi chọn, nhóm cần kiểm tra code, checkpoint, license, cách cài trên Windows/Python 3.13, yêu cầu GPU và kết quả với WAV tham chiếu dysarthria. [Bài báo Twinkle-VC](https://aclanthology.org/2025.vlsp-1.15/) · [Repo được nhóm nghiên cứu liên kết/tra cứu](https://github.com/Twinkle-Team/voice_conversion)

**Rủi ro quan trọng:** VC có thể giữ hoặc đưa trở lại một số đặc trưng rối loạn phát âm do nó lấy WAV dysarthria làm giọng đích. Model VC tiếng Việt thông thường chưa chắc hiểu phần nào của WAV là nhận dạng giọng và phần nào là lỗi vận động lời nói. Vì vậy phải đánh giá cả độ rõ lẫn độ giống.

### Hướng C — model TTS cá nhân hóa có nhận biết dysarthria

Đây là hướng gần nhất với mục tiêu cuối: model học cách lấy đặc điểm giọng bền vững từ WAV dysarthria, giảm ảnh hưởng của lỗi phát âm khi tổng hợp văn bản mới.

Một nghiên cứu Interspeech 2025 dùng khung teacher–student, knowledge anchoring và curriculum learning; model được huấn luyện trước trên LibriSpeech rồi thử tổng hợp zero-shot với UA-Speech. “Zero-shot” trong bài có nghĩa là khi suy luận với speaker mới thì không phải fine-tune riêng speaker đó; **không có nghĩa là model chưa từng được huấn luyện**. Bài báo báo cáo giảm lỗi phát âm trong thử nghiệm của họ, nhưng dữ liệu và đánh giá không phải tiếng Việt. Trong quá trình rà soát này chưa xác nhận được checkpoint tiếng Việt công khai có thể cài và chạy ngay. Cần xem đây là hướng nghiên cứu/reproduction nếu hai baseline không đủ. [Bài Interspeech 2025](https://www.isca-archive.org/interspeech_2025/jeon25_interspeech.pdf)

Một hướng khác là fine-tune mô hình speech generation lớn, nhưng nghiên cứu thử nghiệm với Parler-TTS ghi nhận khó kiểm soát đồng thời intelligibility và speaker identity. Vì thế, chỉ tăng kích thước model hoặc prompt bằng LLM không đảm bảo ra giọng vừa giống vừa rõ. [Nghiên cứu Parler-TTS tại Interspeech 2025](https://www.pure.ed.ac.uk/ws/portalfiles/portal/555290497/SanchezandKingInterspeech2025CanWeReconstructaDysarthicVoice.pdf)

### Hướng D — voice banking trước khi tình trạng tiến triển

Nếu người dùng đã có WAV rõ của chính họ được thu trước khi lời nói suy giảm, đó thường là nguồn tham chiếu có giá trị cao cho việc giữ giọng cá nhân. Khi có thể, so sánh riêng:

1. WAV giọng hiện tại.
2. WAV giọng cũ/voice bank của cùng người.
3. Giọng preset.

Phải kiểm tra người dùng muốn giữ phiên bản giọng nào. Không tự mặc định rằng giọng trước đây phù hợp hơn giọng hiện tại.

### Vai trò của LLM

LLM không phải model chính để biến WAV thành giọng nói. Phần âm thanh cần TTS/VC hoặc model speech generation. Vì người dùng đã nhập sẵn văn bản, đường mặc định nên giữ nguyên text và không chạy ASR trên WAV tham chiếu.

LLM chỉ nên là thành phần tùy chọn để chuẩn hóa cách đọc số, ký hiệu hoặc chữ viết tắt. Nếu thêm, phải cho người dùng xem văn bản sau chuẩn hóa và không được âm thầm đổi ý nghĩa. Không cần gọi LLM chỉ để tổng hợp một văn bản đã rõ.

## 5. Pipeline đề xuất cho bản thử nghiệm tiếng Việt

```mermaid
flowchart LR
    Text[Text tiếng Việt] --> Split[Chia theo câu, giữ nguyên thứ tự]
    Split --> CleanTTS[TTS tiếng Việt pretrained phát âm rõ]
    Ref[WAV tham chiếu có đồng ý] --> VC[Voice conversion adapter]
    CleanTTS --> VC
    VC --> Join[Ghép câu, kiểm tra WAV]
    Join --> Output[WAV tiếng Việt tải xuống]
    Text --> Eval[Đối chiếu nội dung]
    Output --> Eval
```

### Quy tắc xử lý nội dung

- Văn bản là nguồn chân lý cho nội dung; không cố nhận dạng lại văn bản từ giọng rối loạn.
- Giữ nguyên thứ tự câu và dấu câu trong quá trình chia đoạn.
- Chia đoạn dài theo dấu câu để tránh giới hạn context/độ dài của model; ghép các đoạn theo đúng thứ tự ban đầu.
- Ghi nhận lỗi của từng đoạn thay vì chỉ trả WAV cuối không có thông tin chẩn đoán.
- Khi một đoạn thất bại, trả lỗi cụ thể hoặc cho phép tạo lại đoạn đó; không âm thầm bỏ đoạn và báo thành công.
- Xuất WAV PCM tương thích với trình phát hiện tại; ghi sample rate, số kênh và encoding trong báo cáo thử nghiệm.
- Có thể thêm VAD/chuẩn hóa âm lượng sau khi ghép, nhưng không được dùng xử lý hậu kỳ để che lỗi nội dung hoặc méo tiếng.

### Tách adapter model

Không nên nhồi mọi model mới vào một nhánh duy nhất của V-TTS adapter. Giữ giao diện adapter thống nhất, ví dụ:

```python
class SpeechBackend:
    def synthesize(self, text: str, reference_wav: Path | None) -> AudioResult:
        ...
```

Các backend thử nghiệm có thể là:

- `vtts_zero_shot`: V-TTS hiện tại, baseline.
- `vietnamese_tts`: TTS pretrained tiếng Việt phát âm rõ.
- `twinkle_vc` hoặc `generic_vc`: chuyển waveform nguồn sang giọng đích.
- `clear_tts_vc`: orchestration backend gọi TTS nguồn rồi VC, trả WAV cuối.
- `dysarthria_aware_tts`: chỉ thêm nếu tìm được checkpoint hoặc nhóm tái tạo model.

Giữ API người dùng đơn giản. Chế độ thử nghiệm có thể được đặt qua biến môi trường/cấu hình nội bộ thay vì yêu cầu người dùng cuối hiểu các bước TTS và VC.

## 6. Kế hoạch triển khai theo giai đoạn

### Giai đoạn 0 — chốt định nghĩa và giới hạn

- [ ] Xác nhận nhóm đang nhắm tới dysarthria hay dạng rối loạn lời nói khác.
- [ ] Chốt “giữ giọng” nghĩa là giữ các nét nào: âm sắc, cao độ, giọng vùng miền, giới tính cảm nhận, nhịp điệu, hoặc nhận diện bởi người thân.
- [ ] Chốt rằng đầu ra ưu tiên phát âm rõ toàn bộ văn bản, không sao chép lỗi phát âm có chủ đích.
- [ ] Ghi lại giới hạn dùng dữ liệu và model license.

**Bàn giao:** một đoạn problem statement thống nhất, có thể dùng trong README và báo cáo.

### Giai đoạn 1 — lập benchmark dữ liệu

- [ ] Dùng một số WAV TORGO để kiểm tra đọc WAV, chuẩn hóa sample rate, inference và ghi WAV đầu ra.
- [ ] Giữ TORGO ở local; tạo manifest tối thiểu gồm speaker, utterance, transcript, reference/test split và nguồn/license.
- [ ] Song song tìm người nói tiếng Việt đồng ý tham gia pilot.
- [ ] Thu WAV tiếng Việt cùng transcript, lưu thông tin đồng ý riêng.
- [ ] Tách WAV tham chiếu khỏi các câu test chưa dùng làm reference.

**Bàn giao:** manifest dữ liệu và báo cáo kỹ thuật ngắn; không đưa WAV riêng tư lên Git.

### Giai đoạn 2 — chạy baseline V-TTS

- [ ] Chạy giọng preset với văn bản test để xác nhận pipeline văn bản → WAV.
- [ ] Chạy V-TTS zero-shot với WAV tham chiếu bình thường để xác nhận chế độ clone hiện tại.
- [ ] Chạy cùng chế độ clone với WAV dysarthria nếu model và license cho phép.
- [ ] Ghi model version, commit, checkpoint, môi trường Python/PyTorch, CPU/GPU, thời gian tải model và thời gian inference.
- [ ] Lưu audio output local có mã ẩn danh; không commit.

**Bàn giao:** baseline có thể lặp lại; kết quả phải đánh dấu rõ giới hạn.

### Giai đoạn 3 — kiểm tra TTS tiếng Việt → VC

- [ ] Chọn TTS nguồn tiếng Việt có quyền dùng phù hợp và phát âm được tập câu test.
- [ ] Kiểm tra Twinkle-VC hoặc model VC candidate: code, checkpoint, license, phụ thuộc, OS, Python, CPU/GPU.
- [ ] Thử VC với WAV tham chiếu người nói tiếng Việt khỏe mạnh để xác nhận tích hợp cơ bản.
- [ ] Thử VC với WAV tham chiếu dysarthria; ghi riêng lỗi độ rõ, lỗi giọng và lỗi mất nội dung.
- [ ] Chạy toàn bộ candidate trên cùng danh sách câu và cùng WAV đích.
- [ ] Đánh giá cùng một âm lượng và cùng cách phát lại.

**Bàn giao:** bảng so sánh model và khuyến nghị giữ/bỏ từng candidate.

### Giai đoạn 4 — nối vào app

- [ ] Thêm backend orchestration TTS→VC nhưng giữ V-TTS direct làm baseline.
- [ ] Giữ API hiện tại tương thích hoặc tăng version nếu đổi hợp đồng request.
- [ ] Hiển thị trạng thái rõ: đang sinh câu, ghép WAV, lỗi ở bước nào.
- [ ] Chia text dài theo dấu câu và ghép waveform có kiểm soát.
- [ ] Không ghi reference audio, text cá nhân hoặc output vào log ứng dụng.
- [ ] Kiểm tra thư mục tạm được dọn kể cả khi inference thất bại.
- [ ] Bổ sung cấu hình backend và đường dẫn cache rõ ràng; không commit secret hoặc `.env`.
- [ ] Cập nhật README, kiến trúc, model card, license notices và hướng dẫn cài model mới.

**Bàn giao:** app có thể chuyển giữa baseline và pipeline mới; tài liệu phản ánh đúng backend thực sự có.

### Giai đoạn 5 — pilot đánh giá người dùng

- [ ] Dùng câu test có transcript đã biết, không trùng hoàn toàn với câu tham chiếu.
- [ ] Có ít nhất hai kiểu nghe nếu người tham gia đồng ý: người quen với giọng và người ít quen hơn.
- [ ] Trộn thứ tự audio và ẩn tên model khi người nghe chấm để giảm thiên lệch.
- [ ] Thu đánh giá riêng về độ rõ, giống giọng, tự nhiên, tốc độ, mệt khi nghe và mức chấp nhận của người dùng.
- [ ] Hỏi trực tiếp người dùng muốn giọng nào; điểm số của người nghe khác không thay thế lựa chọn này.
- [ ] Ghi lỗi cụ thể: bỏ từ, đổi từ, sai thanh điệu, sai tên riêng, đoạn không sinh được, giọng xa lạ, âm thanh méo.

**Bàn giao:** kết quả pilot có phương pháp, số clip, số người nghe và giới hạn diễn giải.

### Giai đoạn 6 — quyết định có cần huấn luyện/adapt không

Chỉ chuyển sang fine-tune/reproduction khi có bằng chứng từ pilot rằng:

- V-TTS direct không giữ được nhận dạng hoặc phát âm không đủ rõ; và
- TTS→VC cũng không đạt yêu cầu của người dùng; và
- Nhóm có dữ liệu tiếng Việt được phép dùng, nguồn lực tính toán và người phụ trách model.

Trước khi bắt đầu train, nhóm phải viết rõ: model base, dữ liệu train/validation/test, quyền sử dụng, mục tiêu loss/metric, compute, khả năng tái lập, và cách đánh giá speaker-disjoint. Không trộn cùng một speaker vào train và test rồi báo cáo kết quả như khả năng tổng quát cho người mới.

## 7. Quy trình đánh giá

### Bộ câu đánh giá

Tạo danh sách câu tiếng Việt chứa:

- Câu ngắn và đoạn nhiều câu.
- Từ có thanh điệu và phụ âm đầu/cuối đa dạng.
- Số, ngày giờ, địa chỉ hoặc tên riêng nếu sản phẩm cần đọc những loại nội dung này.
- Câu mang nhu cầu AAC thực tế như gọi người thân, yêu cầu hỗ trợ, diễn tả đau/mệt, trả lời có/không.
- Một vài câu mới không xuất hiện trong WAV tham chiếu.

Không đưa thông tin sức khỏe riêng tư vào demo công khai nếu chưa được đồng ý cụ thể.

### Các chỉ số cần tách riêng

| Tiêu chí | Cách đo đề xuất | Lưu ý |
|---|---|---|
| Đầy đủ nội dung | Người nghe chép lại; đối chiếu với text đầu vào | Phát hiện bỏ câu, bỏ từ, đổi từ; ưu tiên đánh giá con người |
| CER/WER | Chạy ASR tiếng Việt trên WAV tổng hợp để phát hiện câu đáng kiểm tra | Chỉ là chỉ số chẩn đoán; ASR có bias và không thay cho người nghe |
| Độ giống giọng | Người tham gia và người quen chấm riêng | Speaker embedding có thể lệch khi reference là dysarthric |
| Độ tự nhiên | Người nghe chấm cùng thang điểm và điều kiện | Không gộp với độ dễ hiểu |
| Chấp nhận của người dùng | Người dùng chọn giọng muốn dùng và giải thích lựa chọn | Là tiêu chí quan trọng của AAC |
| Tốc độ và độ tin cậy | Thời gian tổng hợp, thời lượng WAV, lỗi theo đoạn | Đo trên đúng máy triển khai mục tiêu |
| Mệt khi nghe/đọc | Hỏi người dùng và người nghe sau tập câu ngắn | Dừng nếu người tham gia mệt hoặc khó chịu |

### Gợi ý thang điểm

Chấm mỗi hạng mục từ 1 đến 5:

- 1: rất kém/không dùng được.
- 2: kém, phải đoán nhiều.
- 3: hiểu được một phần, còn lỗi rõ.
- 4: tốt, chỉ có lỗi nhỏ.
- 5: rất tốt theo nhu cầu của người chấm.

Không gộp độ rõ và độ giống thành một điểm duy nhất. Một giọng có thể rất rõ nhưng không giống người dùng, hoặc rất giống nhưng khó hiểu.

### Tiêu chí pass/fail kỹ thuật ban đầu

Đây là cổng chất lượng engineering để nhóm dùng khi phát triển, **không phải chuẩn lâm sàng**:

- Mỗi request thành công trả về một WAV hợp lệ, phát được.
- Đầu ra có đủ tất cả các câu theo thứ tự; lỗi ở một đoạn phải được báo, không được âm thầm bỏ.
- Đầu ra không rỗng, không bị cắt giữa câu do giới hạn độ dài.
- Log không chứa text/reference audio cá nhân.
- Các phép so sánh dùng cùng text, WAV tham chiếu và điều kiện phát lại.
- Chỉ kết luận model “đủ rõ/đủ giống” sau khi xem transcript accuracy và phản hồi của người dùng/người nghe; không suy ra từ việc endpoint trả HTTP 200.

Nhóm có thể đặt ngưỡng định lượng sau khi pilot đầu tiên cho thấy phân bố kết quả và người dùng đã thống nhất mức nào là chấp nhận được.

## 8. Quyền riêng tư, an toàn dữ liệu và giấy phép

- Chỉ xử lý WAV có sự đồng ý của người nói hoặc quyền đại diện phù hợp.
- Giữ file WAV gốc và transcript ngoài Git; đặt đường dẫn local vào `.gitignore` trước khi thu dữ liệu.
- Không đưa WAV thật vào issue, pull request, screenshot, log CI hoặc demo công khai.
- Không lưu tên thật hoặc chẩn đoán trong tên file, ID model hay đường dẫn.
- Giới hạn người được truy cập dữ liệu; xóa khi hết thời hạn đã thông báo.
- Kiểm tra license của corpus, mã nguồn, checkpoint, tokenizer/phonemizer và dữ liệu train riêng biệt. Giấy phép code không tự động cấp quyền dùng weights hoặc dữ liệu.
- TORGO giới hạn mục đích ở học thuật phi lợi nhuận; UA-Speech còn hạn chế truy cập và cấm redistrib. Không dùng hai nguồn này cho thương mại nếu chưa có quyền tương ứng.
- Nếu dùng model/weights có điều khoản non-commercial, không triển khai thương mại khi chưa xin phép.
- App hiện tại chạy local mặc định; nếu thay đổi để gọi cloud API, phải cập nhật thông báo rõ dữ liệu nào rời khỏi máy và xin đồng ý trước.

## 9. Mẫu báo cáo cho mỗi lần thử model

```text
Experiment ID:
Ngày:
Người thực hiện:

Model/backend:
Code commit:
Checkpoint/version/hash:
License/điều khoản:
Python/PyTorch/OS:
Thiết bị CPU/GPU:

Dataset và speaker ID giả danh:
Ngôn ngữ:
Số WAV reference:
Số câu test:
Reference và test có tách biệt không:

Input text ID:
Output WAV path local:
Sample rate / channels / encoding:
Thời gian tổng hợp:
Lỗi runtime:

Transcription accuracy hoặc CER/WER (nếu có):
Điểm độ rõ:
Điểm độ giống giọng:
Điểm tự nhiên:
Người dùng có chấp nhận không:
Lỗi nghe thấy cụ thể:

Kết luận:
Giới hạn:
Quyết định: giữ / thử tiếp / loại:
```

Không đưa đường dẫn máy cá nhân, tên thật, WAV hoặc transcript nhạy cảm vào bản báo cáo chia sẻ. Dùng ID ẩn danh và trích số liệu cần thiết.

## 10. Quyết định đề xuất cho nhóm

Thứ tự nên làm:

1. **Không bỏ V-TTS hiện tại:** giữ làm baseline direct reference.
2. **Xác minh dữ liệu:** TORGO để thử flow tiếng Anh; thu pilot tiếng Việt có đồng ý để xác minh mục tiêu thật.
3. **Thử TTS tiếng Việt phát âm rõ → VC tiếng Việt:** kiểm tra Twinkle-VC và model candidate khác về checkpoint, license và chạy được trên môi trường dự án.
4. **So sánh trên cùng tập câu:** đo nội dung đầy đủ, độ rõ, giống giọng, tự nhiên, tốc độ và phản hồi người dùng.
5. **Chỉ nghiên cứu huấn luyện sau khi có kết quả baseline và dữ liệu được phép dùng.** Hướng dysarthria-aware trong nghiên cứu là một hướng tham khảo, không phải model tiếng Việt có sẵn được xác nhận.

### Kết luận kỹ thuật

Đường ngắn nhất để kiểm tra giả thuyết của project là:

```text
Text tiếng Việt
  → TTS tiếng Việt rõ
  → voice conversion bằng WAV tham chiếu của người dùng
  → WAV đầu ra
```

Với repo hiện tại, cần xem pipeline này là backend thử nghiệm mới, còn V-TTS direct là baseline. Không có cơ sở để hứa rằng một WAV bất kỳ sẽ tạo ra giọng vừa giống hệt người dùng vừa rõ hoàn toàn. Điều đó phải được kiểm chứng với WAV tiếng Việt có phép dùng và người nghe phù hợp.

## 11. Nguồn tham khảo

1. [TORGO Database — University of Toronto](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html)
2. [UA-Speech — University of Illinois](https://speechtechnology.web.illinois.edu/uaspeech/)
3. Jeon et al. (2025), [Facilitating Personalized TTS for Dysarthric Speakers Using Knowledge Anchoring and Curriculum Learning](https://www.isca-archive.org/interspeech_2025/jeon25_interspeech.pdf)
4. Vu et al. (2025), [Twinkle-VC: A Robust and High-Quality Zero-Shot Voice Conversion System for the VLSP 2025 Shared Task](https://aclanthology.org/2025.vlsp-1.15/)
5. Sanchez Cervera & King (2025), [Can we reconstruct a dysarthric voice with the large speech model Parler TTS?](https://www.pure.ed.ac.uk/ws/portalfiles/portal/555290497/SanchezandKingInterspeech2025CanWeReconstructaDysarthicVoice.pdf)
6. [V-TTS upstream repository](https://github.com/tronghieuit/v-tts)
7. Creer et al. (2013), [Building personalised synthetic voices for individuals with severe speech impairment](https://doi.org/10.1016/j.csl.2012.10.001)

