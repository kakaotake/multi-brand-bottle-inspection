"""Build an editable Vietnamese speaking script as a real OOXML Word document.

Uses only the standard library; source text is kept here for reproducible edits.
"""
from __future__ import annotations

import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'presentation' / 'Bai_Thuyet_Trinh_Bottle_Inspection.docx'

# Each section follows the corresponding slide in Detailed V2, not an invented deck.
SPEECHES = [
(1, 'Mở đầu: bài toán, mục đích và phạm vi', [
'''Kính chào thầy cô và các bạn. Nhóm em xin trình bày đề tài “Xây dựng hệ thống nhận diện thương hiệu và kiểm định chất lượng chai nước đóng chai bằng thị giác máy tính”. Thị giác máy tính có thể hiểu đơn giản là giúp máy tính khai thác thông tin từ hình ảnh. Trong đồ án này, thay vì chỉ hiển thị một tấm ảnh chai nước, chúng em muốn máy trả lời được ba câu hỏi: đây là thương hiệu nào, có dấu hiệu lỗi nào trong năm loại lỗi đã học, và dấu hiệu đó nằm ở đâu trên ảnh.''',
'''Mục đích của đề tài là xây dựng một quy trình hỗ trợ kiểm tra bằng hình ảnh có thể tái lập và đánh giá được bằng số liệu. Khi kiểm tra thủ công, người kiểm tra phải quan sát nắp, nhãn và thân chai. Mô hình của chúng em cũng khai thác những vùng này, nhưng học đặc trưng từ dữ liệu đã gán nhãn. Chúng em không đo trực tiếp độ kín của nắp, thể tích chất lỏng hay thành phần hóa học. Vì vậy, kết quả chỉ phản ánh dấu hiệu thị giác trong phạm vi dữ liệu và góc chụp được hỗ trợ.''',
'''Nhóm tách bài toán thành hai nhiệm vụ. Nhiệm vụ thứ nhất là phân loại thương hiệu: đưa vào một ảnh và trả về một trong bốn nhãn thương hiệu cùng điểm tin cậy. Nhiệm vụ thứ hai là phát hiện lỗi: trả về loại lỗi, khung chữ nhật bao vùng lỗi và điểm tin cậy cho từng khung. Một ảnh có thể có nhiều lỗi nên nhiệm vụ thứ hai không chỉ chọn một nhãn cho cả ảnh.''',
'''Phạm vi hiện tại là một sản phẩm chính trong mỗi ảnh. Nếu có nhiều chai đứng cạnh nhau, chúng em cần bổ sung bước tìm từng chai và tách từng vùng ảnh trước khi phân loại thương hiệu. Bài trình bày gồm bốn phần: dữ liệu và tiền xử lý, thiết kế mô hình, ý nghĩa và diễn biến các chỉ số, cuối cùng là kết quả và hạn chế. Em sẽ đi từ cách tạo dữ liệu đầu vào đến cách diễn giải kết quả, để làm rõ không chỉ mô hình đạt bao nhiêu điểm mà cả những điều các điểm số đó chưa chứng minh được.''',
'''Trước hết, em xin giới thiệu ba nguồn dữ liệu được sử dụng.''',
]),
(2, 'Nguồn dữ liệu: ba bộ gốc và 5.696 ảnh thực tế', [
'''Bộ dữ liệu của nhóm được hợp nhất từ ba bộ công khai. Bộ thứ nhất là Detect Deformed Water Bottles về La Vie, lấy từ Roboflow, sử dụng 3.333 ảnh. Bộ thứ hai là Coca Cola Bottle, cũng từ Roboflow, sử dụng 863 ảnh. Bộ thứ ba là Water Bottle Defect Level Detection từ Kaggle, sử dụng 1.500 ảnh. Tổng cộng là 3.333 cộng 863 cộng 1.500, bằng 5.696 ảnh.''',
'''Ở nguồn thứ ba, cần phân biệt số ảnh của bộ gốc và số ảnh mang thương hiệu Ron 88. Trong 1.500 ảnh của nguồn này có 1.400 ảnh Ron 88 và 100 ảnh chai khác. Khi xây dựng nhãn thương hiệu, nhóm tách 100 ảnh chai khác thành lớp other_brand. Vì vậy, bảng nguồn dữ liệu ghi nguồn Ron 88 là 1.500 ảnh, còn bảng phân bố thương hiệu ghi ron88 là 1.400 ảnh. Hai số này mô tả hai cách thống kê khác nhau và không mâu thuẫn.''',
'''Các hình trên slide minh họa ảnh thật từ từng nguồn. Việc có nhiều nguồn giúp nhóm tiếp cận nhiều kiểu chai và điều kiện chụp hơn. Tuy nhiên, sự khác biệt này cũng tạo khó khăn: nền ảnh, màu nắp, hình dạng chai, bố cục và loại lỗi được gán nhãn có thể khác nhau giữa các nguồn. Nếu một loại lỗi chủ yếu xuất hiện trong một nguồn, mô hình có nguy cơ học cả dấu hiệu của nguồn ảnh thay vì chỉ học dấu hiệu lỗi.''',
'''Ví dụ cụ thể là contamination, tức tạp chất, hiện có annotation ở Ron 88. Mô hình đạt điểm cao với lớp này trên ảnh Ron 88 chưa có nghĩa là sẽ phát hiện tốt tạp chất trên La Vie hoặc Coca-Cola. Đây là lý do nhóm phải thống kê lỗi theo từng thương hiệu và nhấn mạnh nhu cầu đánh giá chéo thương hiệu trong phần hạn chế.''',
'''Số lượng trên slide được tính theo ba tệp ZIP thực tế nhóm đã tải và sử dụng, không lấy một con số đang hiển thị trên website để thay cho dữ liệu đã huấn luyện. Tên bộ dữ liệu trên slide có liên kết đến nguồn gốc. Sau khi thu thập, nhóm không ghép các nhãn một cách trực tiếp mà chuẩn hóa thành hai hệ nhãn riêng. Em xin trình bày hệ nhãn thứ nhất là thương hiệu.''',
]),
(3, 'Bốn nhãn thương hiệu và ý nghĩa của unknown', [
'''Đối với nhận diện thương hiệu, mỗi ảnh có một nhãn cho toàn ảnh. Bốn lớp là lavie với 3.333 ảnh, coca với 863 ảnh, ron88 với 1.400 ảnh và other_brand với 100 ảnh. Những ảnh minh họa trên slide giúp người xem hình dung mỗi lớp gồm kiểu sản phẩm nào. Vì đầu vào giả định có một sản phẩm chính, nhóm không cần vẽ khung định vị thương hiệu cho nhiệm vụ này.''',
'''Dữ liệu bị mất cân bằng khá rõ. La Vie chiếm khoảng 58,5% tổng số ảnh, trong khi other_brand chỉ khoảng 1,8%. Mất cân bằng có nghĩa là mô hình được nhìn thấy số ví dụ của các lớp rất khác nhau. Nếu chỉ dùng độ chính xác chung, một mô hình làm tốt ở lớp đông và làm kém ở lớp ít vẫn có thể đạt điểm tương đối cao. Do đó, nhóm xem thêm Precision, Recall và đặc biệt là Macro F1, chứ không chỉ báo cáo Accuracy.''',
'''Accuracy là số ảnh phân loại đúng chia cho tổng số ảnh. Với mỗi thương hiệu, Precision trả lời: trong các ảnh mô hình nói là thương hiệu này, có bao nhiêu ảnh đúng; Recall trả lời: trong tất cả ảnh thật sự thuộc thương hiệu này, mô hình nhận ra được bao nhiêu. F1 kết hợp Precision và Recall. Macro F1 tính F1 từng lớp rồi lấy trung bình với trọng số bằng nhau, nên một lớp ít ảnh vẫn được xem trọng như lớp nhiều ảnh. Weighted F1 lấy trung bình có tính đến số ảnh thật của từng lớp, nên chịu ảnh hưởng nhiều hơn từ các lớp đông.''',
'''Một khái niệm cần phân biệt là other_brand và unknown. Other_brand là một lớp có ảnh huấn luyện cụ thể; mô hình đã học lớp đó. Unknown là trạng thái hệ thống từ chối kết luận khi điểm tin cậy không đạt ngưỡng. Chúng em không huấn luyện một lớp thứ năm tên unknown, cũng không xem 100 ảnh other_brand là đại diện đầy đủ cho mọi thương hiệu chưa từng gặp.''',
'''Mô hình phân loại vẫn có thể rất tự tin khi nhìn một thương hiệu hoàn toàn mới. Vì vậy, ngưỡng confidence chỉ là một cơ chế hỗ trợ từ chối, chưa phải bảo đảm nhận diện được tất cả ảnh ngoài phân phối huấn luyện. Để kiểm chứng khả năng này, cần có ảnh thương hiệu lạ tách riêng để hiệu chỉnh và kiểm thử. Kết quả hiện tại chủ yếu phản ánh bài toán bốn thương hiệu đã biết. Tiếp theo là hệ nhãn thứ hai: các lỗi sản phẩm.''',
]),
(4, 'Năm lớp lỗi, Bounding Box và nhãn thật', [
'''Ở nhiệm vụ phát hiện lỗi, nhãn không còn là một tên cho toàn bộ ảnh. Mỗi vùng lỗi có một loại lỗi và một Bounding Box, tức khung chữ nhật bao quanh vùng cần quan sát. Năm lớp được chuẩn hóa gồm: loose_cap là nắp lỏng hoặc chưa kín; no_cap là thiếu nắp; label_defect là lỗi hoặc thiếu nhãn sản phẩm; underfilled là thiếu nước; contamination là có tạp chất.''',
'''Nhóm giữ nguyên ý nghĩa của annotation trong dữ liệu. Chẳng hạn với loose_cap, ảnh cung cấp dấu hiệu thị giác của nắp chưa kín, chứ mô hình không thực hiện thử nghiệm cơ học về độ kín. Với underfilled, mô hình học vùng mực nước được gán nhãn là bất thường, không trực tiếp đo số mililít. Với contamination, mô hình học biểu hiện tạp chất nhìn thấy trong ảnh, không xác định được chất đó là gì hay có ảnh hưởng hóa học như thế nào.''',
'''Các hình trên slide là minh họa từ nhãn thật, còn gọi là Ground Truth, viết tắt là GT. Khung được vẽ theo annotation có sẵn để giải thích mô hình phải học gì. Đây chưa phải khung do mô hình dự đoán, nên các hình này không có confidence. Một số ảnh được phóng vùng lỗi để dễ nhìn trên slide; thao tác minh họa đó không đồng nghĩa nhóm cắt ảnh huấn luyện hoặc thay đổi annotation gốc.''',
'''Hai hệ ID thương hiệu và lỗi hoàn toàn độc lập. Ví dụ, ID 3 trong cấu hình thương hiệu là other_brand, nhưng ID 3 trong cấu hình phát hiện lỗi là underfilled. ID chỉ là mã số trong từng nhiệm vụ, không phải một danh sách dùng chung. Trong mã nguồn, tên lớp được đọc từ cấu hình và từ thông tin của mô hình để tránh gán nhầm do giả định thứ tự số.''',
'''Một ảnh có thể có nhiều dòng annotation và nhiều lỗi đồng thời. Mỗi dòng định dạng YOLO gồm class ID, tọa độ tâm x, tọa độ tâm y, chiều rộng và chiều cao của khung; bốn đại lượng hình học được chuẩn hóa theo kích thước ảnh. Nhờ chuẩn hóa, tọa độ có ý nghĩa tương đối, ví dụ tâm x bằng 0,5 nghĩa là nằm ở giữa chiều ngang. Từ hai hệ nhãn này, nhóm xây dựng quy trình hợp nhất và kiểm tra dữ liệu.''',
]),
(5, 'Quy trình chuẩn hóa, kiểm tra và chia dữ liệu', [
'''Quy trình có bảy bước nhưng có thể hiểu theo ba chặng. Chặng thứ nhất là thu thập và thống nhất định dạng. Ba nguồn không hoàn toàn giống nhau về cách annotation: có nguồn chứa Polygon, tức đường bao nhiều đỉnh, và có nguồn có sẵn Bounding Box. Vì mô hình phát hiện lỗi cần khung chữ nhật, nhóm quy Polygon về hộp bao bằng cách lấy hoành độ nhỏ nhất, lớn nhất và tung độ nhỏ nhất, lớn nhất của các đỉnh.''',
'''Sau đó, tâm khung được tính bằng trung bình hai biên, chiều rộng và chiều cao bằng hiệu hai biên. Các tọa độ được đưa về định dạng YOLO chuẩn hóa. Kết quả đối chiếu dữ liệu gốc xác nhận có 262 dòng Polygon thuộc lớp lỗi ở bộ Coca-Cola đã được chuyển theo cách này. Việc chuyển Polygon thành hộp bao có thể làm khung chứa thêm một ít nền; đó là hệ quả hình học cần hiểu khi đánh giá độ khít của khung.''',
'''Chặng thứ hai là chuẩn hóa ý nghĩa nhãn và hợp nhất dữ liệu. Các tên lỗi tương đương được ánh xạ vào năm lớp chung. Các nhãn mô tả toàn bộ chai hoặc chai lý tưởng không được biến thành khung lỗi. Nhóm đồng thời bổ sung nhãn thương hiệu cấp ảnh, tách 100 ảnh wrong_bottle của nguồn Ron 88 thành other_brand, rồi ghép đúng từng ảnh với tệp TXT tương ứng. Mục tiêu là thống nhất cách biểu diễn, không tự sáng tạo thêm lỗi mà dữ liệu gốc chưa gán.''',
'''Chặng thứ ba là kiểm tra và chia tập. Mã kiểm tra tìm ảnh không đọc được, nhãn bị thiếu, class ID ngoài phạm vi và tọa độ khung không hợp lệ. Báo cáo audit hiện chưa ghi nhận lỗi định dạng trong phạm vi các kiểm tra này. Tuy nhiên, đúng định dạng không có nghĩa annotation đã đầy đủ về nội dung. Một ảnh có tệp TXT hợp lệ vẫn có thể còn lỗi chưa được người gán nhãn đánh dấu.''',
'''Có 94 ảnh trong danh sách cần rà soát annotation. Các ảnh này được loại khỏi cả huấn luyện và đánh giá detector cho đến khi được xác minh. Những ảnh không có khung lỗi cũng không được mặc định là chai đạt chuẩn. Để đưa một ảnh như vậy vào vai trò ảnh âm tính, cần có bằng chứng rằng ảnh đã được kiểm tra và thật sự không có các lỗi trong phạm vi đánh giá. Đây là điểm quan trọng vì nếu xem nhãn thiếu là ảnh tốt, mô hình có thể bị dạy sai và kết quả đánh giá cũng bị lệch.''',
'''Nhóm còn kiểm tra ảnh trùng và gần trùng. Hash giúp nhận diện ảnh giống nhau ở mức tệp hoặc điểm ảnh; pHash giúp tìm ảnh có hình thức gần giống. Các cặp pHash chỉ là ứng viên, không tự động chứng minh hai ảnh là một sản phẩm. Nhóm gom các nhóm đã xác nhận và các biến thể cùng nguồn vào cùng tập khi chia dữ liệu. Tuy vậy, vẫn còn ứng viên gần trùng chưa rà soát, nên chưa thể khẳng định Test hoàn toàn độc lập. Toàn bộ xử lý phục vụ mô hình được ghi ra dữ liệu dẫn xuất; dữ liệu nguồn được giữ riêng để truy vết.''',
'''Sau quy trình này, nhóm tạo bản chia theo tỷ lệ mục tiêu 80% Train, 10% Validation và 10% Test với seed 42. Em sẽ giải thích vai trò từng tập và vì sao hai mô hình có số ảnh đầu vào khác nhau ở slide tiếp theo.''',
]),
(6, 'Train, Validation, Test và tiền xử lý riêng cho hai model', [
'''Ba tập dữ liệu có ba vai trò riêng. Train là tập mô hình được dùng để cập nhật trọng số, có thể hình dung như phần bài tập để học. Validation là tập dùng theo dõi khả năng làm trên ảnh không tham gia cập nhật, lựa chọn checkpoint và khảo sát ngưỡng. Test được giữ lại để đánh giá cấu hình đã chọn; không dùng Test để thử đi thử lại rồi chọn bộ tham số có điểm đẹp nhất.''',
'''Việc chia được thực hiện theo nhóm và phân tầng thương hiệu, thay vì xáo ngẫu nhiên từng ảnh riêng lẻ. Lý do là hai ảnh gần như giống nhau, hoặc hai phiên bản của cùng ảnh, không nên nằm một ảnh trong Train và một ảnh trong Test. Nếu điều đó xảy ra, mô hình có thể đã nhìn thấy gần như cùng nội dung khi học và điểm Test trở nên lạc quan. Vì phải giữ nguyên nhóm, tỷ lệ thực tế là xấp xỉ 80/10/10 chứ không bắt buộc chính xác tuyệt đối.''',
'''Classifier có 4.558 ảnh Train, 569 ảnh Validation và 569 ảnh Test; cả ba tập đều có đủ bốn thương hiệu. Riêng Test gồm 333 La Vie, 86 Coca-Cola, 140 Ron 88 và 10 other_brand. Detector có 1.981 ảnh Train, 495 ảnh Validation và 492 ảnh Test. Số này thấp hơn vì chỉ chọn ảnh có annotation lỗi hợp lệ và đáp ứng điều kiện lọc hiện tại; ảnh cần review và ảnh nhãn rỗng chưa xác minh không được coi là dữ liệu âm tính.''',
'''Tập detector vì thế chủ yếu là các ảnh có khung lỗi đủ điều kiện được giữ lại. Đây là giới hạn cần ghi nhớ: kết quả trên tập này không trực tiếp đo tỷ lệ báo động nhầm trên một dây chuyền có rất nhiều chai bình thường. Hai mô hình có tập ảnh khác nhau do điều kiện nhãn khác nhau, không phải vì một mô hình được ngẫu nhiên cấp ít dữ liệu hơn.''',
'''Về kích thước đầu vào, classifier dùng ảnh 224 nhân 224. Nhóm thu ảnh theo đúng tỷ lệ rồi đệm vào khung vuông để giữ toàn bộ chai trước khi đưa về kích thước này. Cách làm tránh cắt mất nắp hoặc nhãn. Detector giữ bản ảnh và annotation tương ứng, dùng xử lý kích thước đầu vào của YOLO ở mức 640; nhãn nguồn không bị sửa trực tiếp.''',
'''Data Augmentation là tạo biến thiên đầu vào trong lúc học để mô hình bớt phụ thuộc vào một điều kiện chụp. Nhóm chỉ áp dụng thay đổi nhẹ về sáng và độ bão hòa cho Train, với hsv_s bằng 0,08 và hsv_v bằng 0,10. Nhóm tắt lật, xoay, mosaic, mixup và các biến đổi có nguy cơ đổi ý nghĩa lỗi. Chẳng hạn lật ngược chai có thể làm sai bối cảnh mực nước; cắt mất nắp làm mất thông tin quyết định của lỗi nắp. Validation và Test không được tăng cường ngẫu nhiên. Seed 42 giúp tái lập thao tác chia và huấn luyện, nhưng không bảo đảm mọi thiết bị và phiên bản thư viện tạo ra kết quả giống tuyệt đối.''',
]),
(7, 'Hai mô hình YOLO11 và cách huấn luyện', [
'''Sau khi có dữ liệu, nhóm chọn hai mô hình thuộc họ YOLO11. YOLO là một họ mạng nơ-ron thường dùng cho thị giác máy tính. Chữ n trong YOLO11n chỉ biến thể nhỏ, phù hợp với phạm vi đồ án và hạn chế tài nguyên. Tuy cùng họ, YOLO11n-cls được thiết kế để phân loại toàn ảnh, còn YOLO11n Detection được thiết kế để dự đoán nhiều vùng cùng loại đối tượng hoặc lỗi.''',
'''Cả hai được huấn luyện bằng Transfer Learning, tức học chuyển giao. Thay vì bắt đầu từ các trọng số ngẫu nhiên, mô hình bắt đầu từ trọng số đã học các đặc trưng thị giác trên dữ liệu trước đó, rồi được điều chỉnh cho nhiệm vụ của nhóm. Có thể hình dung mô hình đã biết một số nét, màu và hình dạng cơ bản; quá trình fine-tuning giúp nó liên kết những đặc trưng này với thương hiệu và lỗi chai trong dữ liệu mới. Điều này thường giúp tiết kiệm dữ liệu và thời gian, nhưng không thay thế việc kiểm chứng trên Test.''',
'''Cấu hình huấn luyện dùng AdamW, learning rate khởi tạo 0,001, batch size 16 và tối đa 60 epoch. Epoch là một lượt đi qua tập huấn luyện; batch là nhóm ảnh dùng cho một lần tính toán và cập nhật trọng số. Learning rate điều khiển độ lớn bước điều chỉnh trọng số. AdamW là thuật toán thực hiện các bước điều chỉnh đó. Mục tiêu không phải nhớ tên tham số, mà là hiểu mô hình học dần qua nhiều lần nhìn dữ liệu và cập nhật sai số.''',
'''Nhóm đặt patience bằng 12, nghĩa là cơ chế early stopping sẽ dừng khi tiêu chí theo dõi không cải thiện trong số epoch chờ được cấu hình. Thực tế classifier chạy 13 epoch, detector chạy 35 epoch, nên không được trình bày rằng cả hai đã hoàn thành 60 epoch. Với detector, checkpoint tốt nhất được xác nhận ở epoch 23 bằng cách đối chiếu lịch sử và thông tin checkpoint. Best.pt là tệp trọng số được lưu ở thời điểm tốt nhất theo tiêu chí Validation; last.pt là trạng thái ở cuối quá trình. Hai tệp có thể khác nhau.''',
'''Kết quả classifier trên 569 ảnh Test thuộc bốn lớp đã biết đạt Accuracy và Macro F1 bằng 100%. Đây là kết quả thực tế trên tập hiện có, nhưng không phải cam kết đúng tuyệt đối với mọi ảnh. Với detector, em sẽ phân tích cả quá trình học và kết quả Test ở các slide sau, thay vì chỉ đưa một con số tổng hợp.''',
]),
]

SPEECHES += [
(8, 'Loss: mô hình học gì và có dấu hiệu gì về tổng quát hóa?', [
'''Ở slide này, em giải thích loss trước khi nhận xét đường biểu diễn. Loss có thể hiểu là mức sai lệch mà mô hình phải giảm trong lúc học. Loss nhỏ hơn thường cho thấy mô hình khớp dữ liệu tốt hơn theo hàm mục tiêu đang dùng. Tuy nhiên, loss không phải phần trăm dự đoán sai và cũng không phải Accuracy. Một giá trị loss bằng 0,2 không có nghĩa là sai 20%.''',
'''Detector có ba nhóm loss. Box Loss phản ánh sai lệch của khung dự đoán so với khung thật, nên liên quan đến định vị vùng lỗi. Classification Loss phản ánh sai lệch khi dự đoán loại lỗi, ví dụ phân biệt no_cap và loose_cap. DFL là Distribution Focal Loss; ở mức trực quan, thành phần này giúp mô hình học vị trí các biên khung bằng một biểu diễn phân phối, hỗ trợ tinh chỉnh tọa độ. Người nghe không cần nhớ công thức DFL để hiểu rằng nó liên quan đến chất lượng định vị, không phải một loại lỗi chai thứ sáu.''',
'''Mỗi thành phần có đường Train và Validation. Train loss được tính trên dữ liệu dùng để học; Validation loss được tính trên tập kiểm tra trong quá trình huấn luyện. Chúng em so sánh diễn biến của cùng một thành phần qua epoch, không so độ lớn của Box Loss và Classification Loss để kết luận nhiệm vụ nào quan trọng hơn, vì thang đo của chúng không giống nhau.''',
'''Sau 35 epoch, Train Box Loss giảm từ khoảng 1,264 xuống 0,283; Train Classification Loss giảm từ 2,116 xuống 0,224; Train DFL giảm từ 1,303 xuống 0,770. Điều này cho thấy mô hình ngày càng khớp dữ liệu huấn luyện. Nhưng từ epoch 23 đến epoch 35, Validation Box Loss lại tăng từ khoảng 0,958 lên 1,007 và Validation DFL tăng từ 1,030 lên 1,102. Khả năng định vị trên Validation vì thế không cải thiện tương ứng với Train.''',
'''Đây là dấu hiệu cần theo dõi về khả năng tổng quát hóa: mô hình tiếp tục giảm sai lệch trên dữ liệu đã học nhưng không còn tốt hơn trên dữ liệu Validation. Nó phù hợp với nguy cơ overfitting, tức học quá sát Train, song chỉ riêng các đường này chưa đủ xác định toàn bộ nguyên nhân. Mất cân bằng lớp, khác biệt nguồn và annotation chưa đầy đủ cũng có thể tác động. Kết luận thực hành là không chọn mô hình chỉ vì Train loss thấp nhất; cần xem các chỉ số Validation và checkpoint tốt nhất.''',
]),
(9, 'Precision, Recall, IoU, AP và mAP theo epoch', [
'''Bốn đồ thị ở đây là Precision, Recall, mAP tại IoU 0,50 và mAP trung bình từ IoU 0,50 đến 0,95. Trước khi đọc số, em giải thích thế nào là một dự đoán đúng trong phát hiện lỗi. Dự đoán cần đúng loại lỗi và khung phải đủ khớp với một khung thật chưa được ghép. Độ khớp được đo bằng IoU, tức diện tích phần giao của hai khung chia cho diện tích phần hợp. IoU bằng 1 là khung trùng hoàn toàn; IoU thấp cho thấy khung lệch hoặc có kích thước khác nhiều.''',
'''Ví dụ minh họa, nếu phần giao có diện tích 60 và phần hợp có diện tích 100 thì IoU bằng 0,60. Khung này đạt yêu cầu nếu ngưỡng IoU là 0,50 nhưng không đạt nếu ngưỡng là 0,75. Ví dụ này chỉ giải thích cách tính, không phải số đo từ một ảnh thực nghiệm. IoU phải phân biệt với confidence: IoU đo khung khớp nhãn thật đến đâu khi đánh giá, còn confidence là điểm mô hình đưa ra cho dự đoán.''',
'''Sau khi ghép dự đoán và nhãn, TP là số khung dự đoán đúng; FP là dự đoán nhầm, dư hoặc không ghép được; FN là khung lỗi thật chưa được phát hiện đúng. Precision bằng TP chia cho TP cộng FP, cho biết độ đáng tin của các cảnh báo được đưa ra. Recall bằng TP chia cho TP cộng FN, cho biết mô hình tìm được bao nhiêu trong số lỗi thật đã gán nhãn. Trong kiểm định, FP làm tăng lượt cần xem lại, còn FN có nguy cơ để lọt lỗi.''',
'''AP, tức Average Precision, tổng hợp quan hệ giữa Precision và Recall của một lớp khi thay đổi ngưỡng confidence. mAP là trung bình AP của các lớp. mAP@50 chấp nhận mức khớp khung từ IoU 0,50. mAP@50–95 lấy trung bình qua các mức IoU 0,50; 0,55; tiếp tục đến 0,95, nên khắt khe hơn về định vị. Vì thế, mAP@50 cao nhưng mAP@50–95 thấp hơn đáng kể thường cho thấy mô hình tìm ra vùng lỗi tương đối tốt, song vị trí và kích thước khung chưa ổn định khi yêu cầu khít hơn. Không nên gọi mAP là phần trăm chai được kiểm định đúng.''',
'''Về kết quả, Recall tăng từ 31,23% ở epoch đầu lên 93,70% tại epoch 23. Mô hình đã học cách tìm được nhiều vùng lỗi hơn. Precision trong lịch sử dao động khoảng 86,54% đến 97,67%, cho thấy lượng dự đoán dư vẫn thay đổi. mAP@50–95 đạt mức cao nhất của lịch sử này khoảng 78,85% ở epoch 23, rồi còn 77,70% ở epoch 35. Tại epoch 23, Precision khoảng 96,66%, Recall 93,70% và mAP@50 khoảng 97,65%.''',
'''Nhóm giữ checkpoint epoch 23 đã được đối chiếu với best.pt, thay vì chọn epoch cuối. Việc chọn dựa trên Validation; Test chỉ được dùng báo cáo sau khi đã xác định mô hình. Đây là cách tránh dùng chính bộ đề kiểm tra cuối để quyết định cách học.''',
]),
(10, 'Biểu đồ Results tổng hợp: kết nối các dấu hiệu', [
'''Đồ thị Results của YOLO tổng hợp nhiều đường đã xem vào một hình: các thành phần loss và các chỉ số theo epoch. Mục đích của hình tổng hợp là kiểm tra xem các dấu hiệu có nhất quán với nhau không, thay vì chỉ nhìn một đường đẹp nhất. Biểu đồ được dựng từ lịch sử huấn luyện thật đã khôi phục từ checkpoint và lưu thành CSV; việc dựng lại hình không phải là huấn luyện thêm và không tạo ra một lần thực nghiệm mới.''',
'''Khi nhìn tổng thể, ba Train loss đều giảm khá rõ. Trong khi đó, Validation Box Loss và DFL chững lại rồi tăng nhẹ ở giai đoạn sau. Song song với hiện tượng này, mAP@50 duy trì quanh 97 đến 98% sau giai đoạn đầu, còn mAP@50–95 chủ yếu quanh 77 đến 79% và không tiếp tục tăng đều. Những dấu hiệu này bổ sung cho nhau: mô hình đã học được vùng lỗi, nhưng tiếp tục tối ưu trên Train không mang lại cải thiện tương ứng về khung trên Validation.''',
'''Chênh lệch giữa hai mức mAP không có nghĩa mô hình không dùng được. Nó cho biết chất lượng cần cải thiện nằm ở đâu. Nếu ứng dụng chỉ cần gợi ý vùng có thể có lỗi để con người xem lại, mức định vị tương đối có thể đã hữu ích. Nếu cần khung rất chính xác hoặc kết luận tự động với độ tin cậy cao, hạn chế định vị và annotation phải được giải quyết kỹ hơn.''',
'''Từ hình này, nhóm chưa có căn cứ khẳng định tăng thêm epoch hoặc đổi ngay sang một mô hình lớn sẽ tốt hơn. Những hướng ưu tiên có cơ sở hơn là kiểm tra nhãn ở vùng nắp và mực nước, bổ sung trường hợp khó, rồi so sánh các cấu hình trên cùng cách chia dữ liệu. Em chuyển sang Confusion Matrix của Validation để thấy cụ thể mô hình nhầm ở đâu.''',
]),
(11, 'Confusion Matrix trên Validation: đúng, dư và bỏ sót', [
'''Confusion Matrix là bảng đối chiếu nhãn thật với nhãn dự đoán. Với ma trận phát hiện lỗi đang dùng trên slide, trục ngang là lớp thật, trục dọc là lớp dự đoán. Ô trên đường chéo là khung được ghép và đúng loại lỗi; ô ngoài đường chéo là trường hợp ghép được về vị trí nhưng nhầm loại. Đây là ma trận theo khung lỗi, khác với ma trận thương hiệu tính theo ảnh.''',
'''Ma trận còn có hàng và cột background. Ở hàng background, một khung lỗi thật không được ghép với dự đoán đủ điều kiện, nên thể hiện bỏ sót. Ở cột background, một khung dự đoán không ghép được với khung thật, nên thể hiện dự đoán dư so với annotation hiện có. Background là phần bổ sung để mô tả ghép khung, không phải lớp lỗi thứ sáu mà nhóm huấn luyện.''',
'''Trong 495 ảnh Validation có 513 khung thật, 500 khung nằm trên đường chéo đúng lớp. Có 13 khung thật bị bỏ sót, trong đó 9 khung là underfilled. Ở chiều dự đoán dư, có 67 khung không khớp GT; riêng no_cap chiếm 48. Như vậy, ngoài việc làm tốt phần lớn khung đã gán nhãn, mô hình vẫn có hai vấn đề đáng chú ý: bỏ sót mực nước và tạo thêm cảnh báo ở vùng nắp.''',
'''Hình bên cạnh là ma trận chuẩn hóa theo lớp thật, giúp xem tỷ lệ thay vì chỉ số lượng. Nhờ chuẩn hóa, một lớp có ít khung vẫn nhìn được mức độ nhận diện của riêng lớp đó. Tuy nhiên, ma trận này có cả phần background theo cách triển khai của Ultralytics; không nên cộng mọi ô trong toàn bảng rồi xem như một bảng phần trăm tổng bằng 100%.''',
'''Các số này được tính lại bằng best.pt trên Validation với ngưỡng confidence 0,25 và ngưỡng ghép IoU 0,45 của ma trận. Chúng không phải bộ số TP/FP/FN ở confidence 0,60 mà em sẽ trình bày trên Test. Khi so sánh hai báo cáo, cần xem cùng tập dữ liệu, cùng ngưỡng và cùng quy tắc ghép. Cuối cùng, vì nhãn chưa được chứng minh đầy đủ trên từng thương hiệu, một dự đoán không khớp GT có thể là mô hình báo sai hoặc là vùng thật chưa được gán nhãn; cần nhìn lại ảnh để phân biệt.''',
]),
(12, 'Kết quả Test và sự khác nhau giữa chỉ số tổng hợp với số đếm', [
'''Sau khi xác định mô hình bằng Validation, nhóm đánh giá detector trên 492 ảnh Test. Bốn chỉ số tổng hợp của Ultralytics là Precision 96,02%, Recall 95,88%, mAP@50 bằng 97,86% và mAP@50–95 bằng 78,10%. Nhìn chung, các số này cho thấy khả năng phát hiện khá tốt đối với những lỗi đã có annotation trong tập Test hiện tại.''',
'''Trong đó, mAP@50 cao cho thấy nhiều dự đoán có thể nhận đúng loại lỗi và khớp vùng ở mức IoU 0,50. Khi yêu cầu khung chính xác hơn qua nhiều mức IoU, mAP còn 78,10%, thấp hơn khoảng 19,76 điểm phần trăm. Đây là chênh lệch về điểm phần trăm, không nên nói là mô hình chỉ còn đúng 78,10% số chai. Nó phản ánh một thước đo tổng hợp theo lớp và độ khớp khung.''',
'''Để biết số lượng lỗi cụ thể tại một ngưỡng, nhóm có thêm báo cáo ghép khung class-aware ở confidence 0,60 và IoU 0,50. Class-aware nghĩa là chỉ ghép đúng khi cả loại lỗi và độ khớp vị trí đáp ứng yêu cầu. Kết quả là 493 TP, 28 FP và 18 FN. Có 511 khung thật, đúng bằng 493 cộng 18. Số dự đoán giữ lại là 521, bằng 493 cộng 28. Số khung có thể nhiều hơn 492 ảnh vì một ảnh có thể chứa nhiều lỗi hoặc nhiều dự đoán.''',
'''Bộ số đếm này không được dùng để tính ngược rồi kỳ vọng khớp hoàn toàn với Precision và Recall trong bảng Ultralytics. Bảng tổng hợp của thư viện được tổng hợp theo lớp và theo điểm làm việc của thư viện; báo cáo đếm này dùng một ngưỡng cố định và quy tắc ghép riêng. Nếu cộng gộp trực tiếp bộ số đếm, Precision micro là 493 chia 521, khoảng 94,63%; Recall micro là 493 chia 511, khoảng 96,48%. Đây là hai cách tổng hợp khác nhau, không phải nhóm thay số để làm đẹp kết quả.''',
'''Xét lỗi cụ thể, no_cap tạo ra 16 trong 28 FP, còn underfilled chiếm 12 trong 18 FN. Vì thế, ưu tiên cải thiện có căn cứ là kiểm tra dự đoán dư vùng nắp và trường hợp bỏ sót mực nước. Nhóm không xem các số này là số chai lỗi riêng biệt: đây là số khung. Nếu một chai có hai lỗi thì có thể đóng góp hai khung; nếu cùng một chai xuất hiện nhiều frame video thì càng không được tính mỗi frame là một sản phẩm mới.''',
'''Với classifier, 569 ảnh Test của bốn lớp đã biết đều được phân loại đúng, nên Accuracy, Precision macro, Recall macro, Macro F1 và Weighted F1 đều bằng 100%. Kết quả đó chỉ áp dụng cho bộ ảnh known-brand hiện có. Annotation chưa đầy đủ và ứng viên gần trùng chưa rà soát vẫn là giới hạn của việc diễn giải cả hai mô hình. Tiếp theo, em tách AP theo lớp để tránh việc điểm trung bình che mất lớp khó.''',
]),
(13, 'AP của từng lớp: lớp nào khó và vì sao chưa thể kết luận tuyệt đối?', [
'''Hai biểu đồ thể hiện AP@50 và AP@50–95 của từng loại lỗi. Ở AP@50, loose_cap đạt khoảng 95,98%, no_cap 97,40%, label_defect 98,92%, underfilled 97,52% và contamination 99,50%. Nếu chỉ nhìn biểu đồ thứ nhất, có thể tưởng các lớp gần như tốt tương đương nhau. Biểu đồ thứ hai cho thấy khác biệt rõ hơn khi yêu cầu định vị chặt.''',
'''AP@50–95 của loose_cap là 84,77%, no_cap là 64,56%, label_defect là 75,77%, underfilled là 65,89% và contamination là 99,50%. No_cap và underfilled giảm mạnh so với AP@50. Kết quả này phù hợp với nhận xét trước: mô hình thường tìm được vùng liên quan, nhưng khung có thể chưa khít khi đánh giá ở các ngưỡng IoU cao.''',
'''Một cách lý giải cần kiểm tra bằng ảnh là vùng thiếu nắp thường nhỏ và gần các chi tiết dễ gây nhầm, còn mực nước có thể khó quan sát qua chai trong, ánh phản xạ và nền. Chỉ cần biên khung lệch một khoảng nhỏ trên một vùng hẹp, IoU đã có thể giảm nhiều. Đây là giả thuyết giải thích kết quả, không phải một kết luận nhân quả đã được thí nghiệm riêng.''',
'''Contamination đạt điểm cao nhất nhưng chỉ có 16 khung thật trong Test, và annotation lớp này hiện ở nguồn Ron 88. Ngược lại, underfilled có 290 khung thật, no_cap có 140, label_defect có 43 và loose_cap có 22. Support là số khung thật của từng lớp; đó là thông tin cần đi kèm phần trăm. Điểm rất cao trên một tập nhỏ, cùng nguồn ảnh, chưa chứng minh lớp đó dễ nhất trong mọi điều kiện.''',
'''Nhóm vì vậy không kết luận mô hình đã giải quyết hoàn toàn tạp chất. Điều có thể nói là nó đạt AP cao trên những ví dụ contamination của bộ Test đang có. Để kiểm chứng tổng quát, cần thêm tạp chất với nhiều hình dạng, nền, ánh sáng và thương hiệu, đồng thời xác minh đầy đủ nhãn. Đây cũng là lý do mAP trung bình phải được đọc cùng kết quả từng lớp và số lượng mẫu.''',
]),
(14, 'Confusion Matrix Test: đọc các trường hợp nhầm cụ thể', [
'''Trên Test, ma trận sử dụng confidence 0,25 và IoU 0,45. Trong 511 khung thật, có 498 khung nằm trên đường chéo đúng lớp. Riêng no_cap nhận đúng 136 trong 140 khung, còn underfilled nhận đúng 282 trong 290 khung. Số đúng trên đường chéo cao cho thấy mô hình phân biệt được phần lớn loại lỗi đã được gán nhãn.''',
'''Tuy nhiên, các ô ngoài đường chéo chỉ ra hai trường hợp nhầm lớp cụ thể: một khung thật no_cap được dự đoán thành loose_cap và một khung thật underfilled được dự đoán thành no_cap. Với kiểm định, đây là những trường hợp cần xem lại ảnh vì cùng một cảnh báo lỗi nhưng loại lỗi được giải thích sai. Việc chỉ xem tổng số cảnh báo có thể bỏ qua kiểu sai này.''',
'''Ở cột background còn có 53 dự đoán no_cap không ghép được với khung thật. Vì vậy, đường chéo đậm không có nghĩa không còn dự đoán dư. Một lớp có thể nhận đúng phần lớn nhãn thật, tức Recall tốt, nhưng vẫn tạo nhiều cảnh báo thêm và làm giảm Precision. Đó là lý do chúng em phải phân tích cả hàng, cột và background thay vì chỉ nhìn màu đậm trên đường chéo.''',
'''Hình normalized cho phép so sánh tỷ lệ giữa lớp nhiều và ít khung. Nhưng các số ở slide này khác bộ 493 TP, 28 FP và 18 FN vì điều kiện lọc và ghép khác nhau. Ma trận dùng ngưỡng 0,25, trong khi báo cáo vận hành dùng 0,60, và ngưỡng IoU cũng khác. Ngưỡng confidence thấp hơn có thể giữ lại thêm cả dự đoán đúng lẫn dự đoán sai; không thể đổi một con số mà coi các báo cáo còn lại giữ nguyên.''',
'''Khi trình bày ma trận, nhóm luôn kèm tập dữ liệu và các ngưỡng. Khi xem ảnh nghi là FP, nhóm vẫn đối chiếu annotation vì một khung không khớp GT chưa tự chứng minh vùng đó thật sự không có lỗi. Slide tiếp theo cho thấy ảnh hưởng của thay đổi confidence trên toàn đường cong.''',
]),
(15, 'Đường Precision–Recall, F1 và cách chọn threshold', [
'''Confidence là điểm mô hình gán cho một dự đoán. Ngưỡng confidence quyết định dự đoán nào được giữ lại. Khi đặt ngưỡng thấp, hệ thống nhận nhiều cảnh báo hơn, có thể tìm thêm lỗi nhưng cũng dễ thêm cảnh báo sai. Khi nâng ngưỡng, nhiều cảnh báo yếu bị loại, nhưng một số lỗi thật có điểm thấp cũng bị mất. Xu hướng này thường tạo ra sự đánh đổi giữa Precision và Recall, dù từng đoạn trên dữ liệu hữu hạn có thể dao động.''',
'''Đường Precision–Recall vẽ Precision theo Recall khi thay đổi ngưỡng. Đường ở vùng trên bên phải thường tốt hơn vì vừa giữ được nhiều lỗi vừa có độ chính xác cảnh báo cao. AP tổng hợp chất lượng của đường cho từng lớp. Đây là lý do AP khác với Precision tại một threshold duy nhất.''',
'''F1 là trung bình điều hòa của Precision và Recall, tính bằng hai nhân Precision nhân Recall chia cho tổng Precision cộng Recall. Trung bình điều hòa làm điểm F1 giảm rõ khi một trong hai thành phần thấp. Ví dụ, không thể chỉ báo rất ít trường hợp để đạt Precision cao rồi coi như hệ thống tốt nếu bỏ sót nhiều lỗi. Tuy vậy, F1 xem hai loại sai theo một cách cân bằng chung, chưa thể hiện đầy đủ chi phí thực tế của một lỗi bị bỏ sót so với một cảnh báo dư.''',
'''Đường F1 trên Test đạt đỉnh tổng hợp khoảng 0,96 tại confidence 0,676 theo hình báo cáo. Khi confidence tiến rất gần 1, F1 giảm mạnh vì nhiều dự đoán đúng cũng bị loại. Đường của no_cap thấp hơn nhiều lớp trong phần lớn khoảng ngưỡng, phù hợp với quan sát lớp này còn nhiều dự đoán dư.''',
'''Nhóm không lấy đỉnh 0,676 của Test để chọn lại threshold. Ngưỡng 0,60 dùng trong báo cáo đếm đã được khảo sát trên Validation; Test dùng để đánh giá và mô tả hành vi. Nếu nhìn Test rồi liên tục thay ngưỡng, Test sẽ dần trở thành tập phát triển và không còn là phép kiểm tra độc lập.''',
'''Ngoài ra, ngưỡng dùng để lập báo cáo thăm dò không đồng nghĩa ngưỡng vận hành đã được hiệu chỉnh đầy đủ. Trong code, việc chấp nhận hiệu chỉnh còn phụ thuộc đúng trọng số, đúng tập Validation và bằng chứng dữ liệu. Confidence 0,95 cũng không có nghĩa chắc chắn đúng 95% theo xác suất thực tế nếu mô hình chưa được kiểm chứng hiệu chuẩn. Các ảnh Test tiếp theo sẽ cho thấy dự đoán có điểm cao vẫn có thể nhầm.''',
]),
]

SPEECHES += [
(16, 'Ảnh Test: các dự đoán phù hợp với lỗi đã gán nhãn', [
'''Sau các con số, em trình bày ảnh Test thực tế để kết nối báo cáo với điều người dùng nhìn thấy. Các khung ở hai slide ảnh Test là đầu ra thật của detector, kèm tên lớp và confidence, khác với các khung GT minh họa hệ nhãn ở đầu bài. Những dự đoán này được giữ ở ngưỡng confidence 0,60.''',
'''Ở ảnh La Vie, mô hình dự đoán label_defect với confidence khoảng 90,0%; nhãn thật của ảnh cũng là label_defect. Khung tập trung vùng nhãn bị lỗi thay vì bao toàn bộ chai. Điều chúng em muốn mô hình học là dấu hiệu ở bộ phận liên quan, không phải chỉ nhìn một nền ảnh quen thuộc rồi gán nhãn lỗi cho cả chai.''',
'''Ở ảnh Coca-Cola, mô hình dự đoán loose_cap với confidence khoảng 98,2%, phù hợp loại lỗi đã gán nhãn. Vùng khung ở nắp chai đúng với bộ phận cần quan sát. Ví dụ này cho thấy đầu ra phát hiện lỗi có khả năng chỉ vị trí để người dùng đối chiếu, chứ không chỉ đưa một từ “lỗi” thiếu giải thích.''',
'''Ở ảnh Ron 88, mô hình dự đoán contamination với confidence khoảng 96,3%, trong khi GT cũng ghi contamination. Đây là một ví dụ thuận lợi trong nguồn ảnh lớp này đã được học. Nó minh họa khả năng phát hiện trên dữ liệu hiện có, nhưng không bổ sung bằng chứng cho khả năng phát hiện tạp chất trên các thương hiệu chưa có nhãn contamination.''',
'''Ba ảnh này được chọn để giải thích các đầu ra, không phải một mẫu ngẫu nhiên đủ để thay thế thống kê trên toàn Test. Với một ảnh, việc tên lớp khớp GT cũng chưa tự nói khung đạt mọi ngưỡng IoU; cần xem số liệu định vị để đánh giá toàn diện. Vì vậy, nhóm đặt ví dụ đúng cạnh các trường hợp khó và sai ở slide tiếp theo.''',
]),
(17, 'Ảnh khó: nhiều dự đoán, annotation thiếu và nhầm lớp tự tin cao', [
'''Ảnh thứ nhất cho thấy no_cap được dự đoán với confidence khoảng 77,8%, phù hợp nhãn thật thiếu nắp. Điểm này thấp hơn các ví dụ trước nhưng vẫn vượt ngưỡng 0,60. Nếu tăng threshold quá cao chỉ vì muốn mọi dự đoán đều gần 100%, hệ thống có thể bỏ mất những trường hợp đúng như vậy. Đây là minh họa trực quan cho đánh đổi Precision–Recall.''',
'''Ở ảnh thứ hai, mô hình đưa ra hai vùng: underfilled khoảng 90,6% và loose_cap khoảng 65,7%. Annotation hiện có chỉ ghi underfilled. Theo báo cáo đối chiếu GT, vùng nắp không có nhãn khớp nên có thể bị tính là FP. Tuy nhiên, chỉ từ việc không có annotation, chúng em chưa được phép khẳng định đó chắc chắn là chai không lỗi nắp. Cần người xem lại ảnh và tiêu chí gán nhãn để quyết định đây là dự đoán sai hay annotation còn thiếu.''',
'''Điểm này liên quan trực tiếp đến độ tin cậy của đánh giá. Nếu nhãn thiếu, một dự đoán thật sự đúng có thể bị chấm thành FP; nếu vùng lỗi không được gán và mô hình cũng bỏ qua thì việc bỏ sót đó có thể không được ghi nhận trong thống kê. Vì vậy, nhãn chưa đầy đủ có thể làm điểm số lệch theo nhiều hướng. Nhóm không dùng giả thuyết thiếu nhãn để tự loại các lỗi mô hình khỏi báo cáo; chỉ ghi nhận là trường hợp cần xác minh.''',
'''Ở ảnh thứ ba, GT là no_cap nhưng mô hình dự đoán loose_cap với confidence khoảng 97,2%. Đây là ví dụ đặc biệt quan trọng: tự tin cao vẫn có thể sai loại lỗi. Với cách ghép class-aware của báo cáo vận hành, dự đoán loose_cap không ghép được với GT no_cap nên tạo một FP cho lớp dự đoán và một FN cho lớp thật. Không được tính là đúng chỉ vì mô hình đã phát hiện điều gì đó ở vùng nắp.''',
'''Từ những ảnh này, hướng cải thiện cụ thể là bổ sung ví dụ phân biệt thiếu nắp và nắp lỏng, thống nhất cách gán vùng nắp, kiểm tra các trường hợp có nhiều lỗi, và xây dựng quy trình rà soát annotation. Confidence giúp sắp xếp mức độ ưu tiên kiểm tra nhưng không thay thế nhãn chuẩn hay người xác minh. Phần kết luận sẽ tổng hợp những gì đã đạt và những điều còn phải làm.''',
]),
(18, 'Kết luận: thành quả thực nghiệm và ý nghĩa thực tế', [
'''Qua đồ án, nhóm đã xây dựng được một quy trình từ dữ liệu đến đánh giá cho bài toán nhận diện thương hiệu và phát hiện lỗi chai bằng hình ảnh. Về dữ liệu, nhóm hợp nhất ba nguồn thành 5.696 ảnh, chuẩn hóa bốn lớp thương hiệu và năm lớp lỗi, tạo dữ liệu dẫn xuất có thông tin truy vết và chia tập theo nhóm với seed cố định. Việc chuẩn hóa giúp hai mô hình cùng khai thác một nguồn dữ liệu hợp nhất nhưng dùng đúng loại annotation của từng nhiệm vụ.''',
'''Về mô hình, nhóm huấn luyện hai YOLO11 bằng học chuyển giao. Classifier trả về thương hiệu; detector trả về nhiều loại lỗi, vị trí và confidence. Với detector, lịch sử thật gồm 35 epoch, best.pt được xác nhận tại epoch 23. Việc trực quan lại lịch sử chỉ đọc các kết quả đã có, không tạo trọng số hoặc số liệu thực nghiệm giả.''',
'''Về kết quả, classifier đạt Accuracy và Macro F1 bằng 100% trên 569 ảnh Test thuộc bốn lớp đã biết. Detector đạt Precision 96,02%, Recall 95,88%, mAP@50 là 97,86% và mAP@50–95 là 78,10% trên 492 ảnh Test. Các ví dụ cho thấy mô hình có thể đưa ra dự đoán phù hợp về loại lỗi và vùng lỗi. Đồng thời, thống kê chỉ ra dự đoán dư vùng nắp, bỏ sót thiếu nước và một số trường hợp nhầm lớp dù confidence cao.''',
'''Ý nghĩa của kết quả là nhóm đã có một nền tảng hỗ trợ sàng lọc bằng thị giác và một quy trình phân tích sai số cụ thể. Nhóm chưa kết luận hệ thống đã thay thế kiểm định chất lượng thực tế hoặc phát hiện mọi lỗi trên mọi thương hiệu. Chất lượng nhìn thấy trong ảnh chỉ là một phần của chất lượng sản phẩm; một chai không có dấu hiệu bất thường trong năm lớp này vẫn chưa được chứng minh an toàn theo mọi tiêu chí.''',
'''Điểm nhóm rút ra là không thể đánh giá mô hình chỉ bằng một con số cao. Cần xem cùng lúc nguồn dữ liệu, sự đầy đủ của annotation, độ độc lập của Test, từng loại lỗi, ngưỡng confidence và ảnh sai thực tế. Em xin kết thúc phần kết quả bằng các hạn chế cùng thứ tự cải thiện ở slide cuối.''',
]),
(19, 'Hạn chế, hướng phát triển và lời kết', [
'''Hạn chế đầu tiên là annotation chưa được xác minh đầy đủ theo từng thương hiệu. Việc một thương hiệu không có nhãn cho một lỗi không chứng minh thương hiệu đó không có lỗi này. Chẳng hạn contamination hiện chủ yếu có nhãn ở Ron 88. Hướng ưu tiên là rà soát đủ năm loại lỗi, xử lý danh sách ảnh cần review và xác nhận ảnh âm tính trước khi dùng chúng để đánh giá khả năng kết luận đạt chuẩn.''',
'''Hạn chế thứ hai là vẫn còn ứng viên gần trùng giữa các tập chưa được rà soát hết. Các nhóm đã xác nhận được giữ cùng tập, nhưng đó chưa phải bằng chứng mọi phiên chụp và mọi đối tượng đã độc lập hoàn toàn. Ảnh cùng chai hoặc cùng bối cảnh quá giống nhau có thể làm điểm Test cao hơn khả năng áp dụng ngoài thực tế. Hướng cải thiện là bổ sung thông tin phiên chụp hoặc đối tượng, kiểm tra các nhóm nghi ngờ, rồi tạo một phiên bản chia tập mới có tài liệu rõ ràng. Nếu Test cũ đã được dùng để ra quyết định phát triển thì phải thừa nhận vai trò đó và có tập kiểm tra độc lập mới.''',
'''Hạn chế thứ ba là sự lệch giữa thương hiệu, nguồn ảnh và lớp lỗi. Nhóm cần thêm ảnh có lỗi tương thích trên nhiều thương hiệu, rồi làm thí nghiệm huấn luyện một thương hiệu và đánh giá ở thương hiệu khác, hoặc học hai thương hiệu và giữ lại một thương hiệu để kiểm thử. Chỉ so sánh các lớp có annotation đầy đủ, tương thích. Hiện nhóm chưa có kết quả hoàn tất cho những thí nghiệm này nên không trình bày chúng như một thành tựu đã đạt.''',
'''Tương tự, khả năng unknown, ảnh hưởng riêng của augmentation, ảnh hưởng của cân bằng dữ liệu và tốc độ vận hành vẫn cần thí nghiệm có kiểm soát. Muốn biết augmentation có giúp hay không, phải so sánh bật và tắt trên cùng cách chia và điều kiện phù hợp, tốt hơn là lặp lại với nhiều seed. Một kết quả đơn lẻ chưa chứng minh được nguyên nhân cải thiện. Muốn đánh giá tốc độ, cần ghi thiết bị, kích thước ảnh, batch và cách đo; nhóm không tự gán một con số FPS khi chưa có báo cáo tương ứng.''',
'''Về định hướng sử dụng, mã nguồn đã có lớp kiểm tra điều kiện trước khi kết luận, nhưng việc có code không đồng nghĩa điều kiện đã được kiểm chứng. Nếu ảnh mờ, thương hiệu chưa xác định, ngưỡng chưa được hiệu chỉnh cho đúng trọng số hoặc phạm vi annotation chưa đủ, kết quả cần được giữ ở REVIEW. Không phát hiện khung lỗi không tự động có nghĩa PASS. Chi tiết quy tắc này em để trong phần câu hỏi dự phòng, còn trọng tâm bài hôm nay là dữ liệu, mô hình và kết quả thực nghiệm.''',
'''Thông điệp cuối cùng của nhóm là: ưu tiên làm dữ liệu đáng tin, đánh giá độc lập và hiểu rõ kiểu sai trước khi tăng độ phức tạp mô hình. Đồ án đã cho kết quả khả quan trong phạm vi dữ liệu hiện có, đồng thời xác định được các bước tiếp theo bằng bằng chứng từ loss, chỉ số theo lớp và ảnh dự đoán sai. Phần trình bày của nhóm em đến đây là kết thúc. Em cảm ơn thầy cô và các bạn đã lắng nghe; nhóm em xin nhận câu hỏi.''',
]),
]

QUESTIONS = [
('Tại sao không dùng một mô hình duy nhất cho cả thương hiệu và lỗi?',
 '''Hai nhiệm vụ có annotation khác nhau: thương hiệu là nhãn toàn ảnh, lỗi là các khung theo vùng và có thể nhiều lỗi cùng lúc. Hai mô hình cho phép sử dụng đúng dữ liệu sẵn có và đánh giá riêng từng nhiệm vụ. Một thiết kế đa nhiệm là hướng có thể thử nhưng cần thêm thiết kế, dữ liệu và so sánh; nhóm chưa có thí nghiệm chứng minh hai mô hình luôn tốt hơn mọi phương án khác.'''),
('Vì sao tổng dữ liệu là 5.696 nhưng detector không dùng hết?',
 '''Đủ nhãn thương hiệu không đồng nghĩa đủ annotation lỗi. Bản dẫn xuất classifier có 5.696 ảnh; detector giữ 2.968 ảnh đủ điều kiện hiện tại, gồm 1.981 Train, 495 Validation và 492 Test. Danh sách 94 ảnh cần review bị loại khỏi detector; ảnh nhãn rỗng chưa xác minh không được xem là negative. Không cộng số ảnh nhãn rỗng và số ảnh review như hai nhóm chắc chắn tách rời vì chúng có thể chồng nhau.'''),
('Vì sao không chia đúng 80/10/10 một cách tuyệt đối?',
 '''Nhóm chia theo nhóm ảnh và theo thương hiệu. Một nhóm không bị xé giữa các tập, nên số ảnh có thể lệch nhẹ tỷ lệ mục tiêu. Detector sau đó còn được lọc điều kiện annotation; tỷ lệ ảnh đủ điều kiện không bắt buộc còn đúng 80/10/10. Hàm chia hiện phân tầng theo brand và giữ nhóm, chưa bảo đảm cân bằng đồng thời mọi tổ hợp nhiều lỗi.'''),
('Có thể nói dữ liệu đã hết rò rỉ chưa?',
 '''Chưa. Không còn cặp thuộc nhóm đã xác nhận bị chia chéo không có nghĩa mọi ảnh gần trùng đã được xử lý. Vẫn còn ứng viên pHash chưa xác minh và thiếu thông tin đầy đủ về phiên chụp. Cần trình bày đúng giới hạn này, nhất là khi classifier đạt 100%.'''),
('Accuracy 100% có phải là mô hình hoàn hảo?',
 '''Không. Nó nghĩa là mô hình phân loại đúng 569 ảnh Test của bốn lớp đã biết trong báo cáo hiện có. Other_brand ở Test chỉ có 10 ảnh. Kết quả chưa bao phủ mọi chai, góc chụp, nhãn mới hay thương hiệu lạ; tính độc lập của ảnh còn cần rà soát. Không được chuyển kết luận trên một tập hữu hạn thành bảo đảm ngoài thực tế.'''),
('Unknown được đánh giá thế nào cho đúng?',
 '''Cần bộ ảnh thương hiệu chưa tham gia huấn luyện và chia rõ phần dùng hiệu chỉnh với phần kiểm thử. Có thể thử giữ hẳn một thương hiệu ra ngoài quá trình huấn luyện rồi đo tỷ lệ từ chối trên thương hiệu đó, đồng thời đo tỷ lệ vẫn chấp nhận đúng ở thương hiệu đã học. Confidence softmax cao có thể xuất hiện ở ảnh lạ, nên chỉ chọn một ngưỡng không bảo đảm giải quyết OOD. Other_brand đã có trong Train không phải bằng chứng độc lập cho unknown.'''),
('Tại sao best.pt ở epoch 23 mà huấn luyện kết thúc epoch 35?',
 '''Sau epoch tốt nhất, quá trình vẫn theo dõi thêm để xem có cải thiện không. Patience cấu hình là 12. Lịch sử detector dừng ở 35 epoch và checkpoint tốt nhất được đối chiếu ở epoch 23. Best.pt giữ trọng số tốt nhất theo tiêu chí Validation; chạy thêm không tự động làm best.pt chuyển thành epoch cuối.'''),
('mAP@50 là 97,86% thì có thể nói 97,86% chai được kiểm định đúng không?',
 '''Không. mAP trung bình AP của các lớp tại một hoặc nhiều ngưỡng IoU, liên quan đến xếp hạng dự đoán và đường Precision–Recall. Nó không phải tỷ lệ đúng theo chai. Muốn đánh giá theo sản phẩm phải định nghĩa tiêu chí đạt/không đạt cho từng sản phẩm, dữ liệu nhãn sản phẩm đầy đủ và đơn vị đếm rõ ràng.'''),
('Tại sao mAP@50–95 thấp hơn nhiều mAP@50?',
 '''Ngưỡng IoU cao đòi hỏi khung khít hơn. Mô hình có thể xác định đúng khu vực nhưng biên khung lệch nên vẫn đạt IoU 0,50 mà không đạt các mức cao hơn. Chênh lệch gợi ý hạn chế định vị và có thể liên quan cách annotation, nhất là vùng nhỏ, hẹp hoặc chuyển từ Polygon; cần kiểm tra trực tiếp thay vì khẳng định một nguyên nhân duy nhất.'''),
('Tại sao 493/28/18 không cho đúng Precision 96,02% và Recall 95,88%?',
 '''Số đếm dùng confidence cố định 0,60, IoU 0,50 và ghép class-aware một-một. Từ đó P micro = 493/521 ≈ 94,63%, R micro = 493/511 ≈ 96,48%, F1 micro ≈ 95,54%. Bảng Ultralytics tổng hợp theo lớp và điểm làm việc của thư viện, nên không phải phép cộng gộp đó. Ma trận lại dùng confidence 0,25 và IoU 0,45. Cần nêu điều kiện thay vì đặt ba báo cáo cạnh nhau như cùng một phép tính.'''),
('Dự đoán sai loại nhưng đúng vùng có được tính đúng không?',
 '''Trong báo cáo vận hành class-aware, không. Nếu GT là no_cap nhưng dự đoán loose_cap thì dự đoán không ghép được đúng lớp: có thể tạo FP ở loose_cap và FN ở no_cap. Ma trận của thư viện có thể biểu diễn trường hợp đó ở ô ngoài đường chéo sau bước ghép không gian; hai cách trình bày cần được phân biệt.'''),
('Nếu GT thiếu thì báo cáo còn giá trị không?',
 '''Báo cáo vẫn có giá trị mô tả trên annotation hiện có và chỉ ra trường hợp cần kiểm tra, nhưng phải ghi rõ là thăm dò. Không tự sửa số đếm bằng phỏng đoán. Cần lập quy trình xác minh, cập nhật một phiên bản annotation có truy vết và đánh giá lại trong điều kiện phù hợp.'''),
('Có thể kết luận contamination là lớp dễ nhất không?',
 '''Chưa thể. AP khoảng 99,50% trên Test hiện có rất cao nhưng lớp này chỉ có 16 GT, với annotation ở nguồn Ron 88. Dữ liệu ít và cùng nguồn có thể thuận lợi. Cần bổ sung trường hợp khó và thương hiệu khác có nhãn đầy đủ trước khi so sánh mức độ dễ khó một cách khái quát.'''),
('Code đưa ra PASS, FAIL và REVIEW theo điều kiện nào?',
 '''InspectionPipeline kiểm tra chất lượng ảnh và yêu cầu xác nhận một sản phẩm chính trước khi chạy hai mô hình. Sau suy luận, code kiểm tra thương hiệu có được chấp nhận, artifact hiệu chỉnh có hợp lệ với đúng SHA-256 của hai trọng số và đúng các ngưỡng hay không. Nếu chưa đạt, giữ REVIEW. Chỉ sau các điều kiện đó, lỗi confidence cao thuộc phạm vi lớp đã kiểm chứng trên brand mới dẫn tới FAIL. Nếu có lỗi chưa kiểm chứng, vùng nghi lỗi điểm thấp hoặc thiếu bằng chứng đủ cả năm lỗi, vẫn REVIEW. PASS chỉ khi các điều kiện đã hợp lệ, không có vùng lỗi/candidate và phạm vi cả năm lớp đã được xác minh. Đây là logic đã có trong code; cấu hình coverage và calibration hiện chưa đủ để coi là đã vận hành được PASS.'''),
('Vì sao có lỗi confidence hơn 90% mà ứng dụng vẫn REVIEW?',
 '''Confidence mô hình và độ đủ điều kiện kết luận là hai thứ khác nhau. Pipeline hiện kiểm tra calibration và coverage trước khi cho kết luận vận hành. Nếu ngưỡng chưa hiệu chỉnh cho đúng hai tệp trọng số, hoặc lớp lỗi chưa được kiểm chứng trên thương hiệu đó, REVIEW là đúng logic hiện tại. Không nên đổi một cờ calibrated thành true để bỏ qua bằng chứng cần có.'''),
('Nguồn dữ liệu gốc có bị di chuyển hay sửa khi chia tập không?',
 '''Không. Code chia tập ghi manifest mô tả ảnh thuộc tập nào, còn bước chuẩn bị tạo thư mục dẫn xuất. Ảnh classifier được đệm và xuất riêng; ảnh và label detector được sao chép sang bản chuẩn bị. Mã có kiểm tra hash để phát hiện nguồn thay đổi so với audit. Chuyển Polygon và chuẩn hóa nhãn được hiểu là bước tạo bản hợp nhất; không ghi đè ba bộ ZIP nguồn.'''),
('Mô hình có chạy CPU được không? Có thể báo FPS chưa?',
 '''Code chọn CPU khi không có CUDA; chạy được không đồng nghĩa đạt thời gian thực. Tốc độ phụ thuộc thiết bị, kích thước ảnh, đọc video, vẽ và hiển thị. Một thời gian suy luận trên một ảnh không đại diện FPS ổn định. Cần đo có warm-up, lặp lại trên đầu vào đại diện và ghi cấu hình phần cứng; hiện không đưa số FPS chưa được kiểm chứng vào bài nói.'''),
('Ứng dụng có những gì nếu thầy cô hỏi thêm về code?',
 '''Mã nguồn có các module classifier, detector, pipeline kiểm định, xử lý ảnh/video/camera và giao diện Streamlit. Video xuất kết quả theo frame, gồm timestamp, brand, confidence, loại lỗi, trạng thái và thời gian; camera trình duyệt dùng giải pháp phù hợp thay vì chỉ lấy webcam server. Mô hình được cache để tránh nạp lại mỗi ảnh. Đây là phần dự phòng giải thích code, không đưa trở lại thành phần hệ thống riêng trong 19 slide đã bỏ phần đó. Đếm frame có lỗi không phải đếm sản phẩm lỗi; cần tracking nếu muốn đếm sản phẩm riêng biệt.'''),
]

GLOSSARY = [
('Annotation / Ground Truth (GT)', 'Nhãn tham chiếu dùng để dạy và chấm mô hình; GT đúng định dạng vẫn có thể thiếu hoặc sai về nội dung.'),
('Bounding Box', 'Khung chữ nhật chỉ vị trí vùng lỗi; một ảnh có thể có nhiều khung.'),
('Confidence', 'Điểm mô hình gán cho dự đoán; chưa tự là xác suất đúng đã được hiệu chuẩn.'),
('Threshold', 'Ngưỡng để giữ hoặc từ chối dự đoán; phải chọn trên dữ liệu phát triển/Validation thích hợp.'),
('Epoch / Batch', 'Một lượt qua Train / một nhóm ảnh trong một bước tính toán cập nhật.'),
('Transfer Learning', 'Khởi tạo từ trọng số đã học trước, rồi điều chỉnh cho nhiệm vụ mới.'),
('TP / FP / FN', 'Khung đúng / khung nhầm hoặc dư / khung thật bị bỏ sót, phụ thuộc ngưỡng và quy tắc ghép.'),
('Precision / Recall', 'TP/(TP+FP) / TP/(TP+FN): độ đúng trong cảnh báo / mức tìm được trong GT.'),
('F1', '2PR/(P+R): chỉ số cân bằng Precision và Recall khi P+R khác 0.'),
('IoU', 'Diện tích giao hai khung chia diện tích hợp; dùng đo độ khớp vị trí với GT.'),
('AP / mAP', 'Tổng hợp đường Precision–Recall cho một lớp / trung bình AP qua các lớp.'),
('mAP@50 / mAP@50–95', 'mAP với ngưỡng IoU 0,50 / trung bình qua 10 mức IoU từ 0,50 đến 0,95, bước 0,05.'),
('Support', 'Số nhãn thật: ảnh trong phân loại, khung trong phát hiện lỗi.'),
('Closed-set / Unknown', 'Đánh giá các lớp đã học / trạng thái từ chối; không đồng nhất unknown với other_brand.'),
('Overfitting / Leakage', 'Học quá sát Train / thông tin quá giống hoặc liên quan bị lọt giữa các tập làm đánh giá lạc quan.'),
('Provisional', 'Kết quả thăm dò, còn điều kiện dữ liệu hoặc kiểm chứng chưa hoàn tất.'),
]

SOURCES = [
('Slide đối chiếu', 'presentation/Bottle_Inspection_Detailed_V2.pptx (19 slide).'),
('Nguồn La Vie – Roboflow', 'https://universe.roboflow.com/datq-thanh/detect-deformed-water-bottles-sy25k/dataset/1'),
('Nguồn Coca-Cola – Roboflow', 'https://universe.roboflow.com/coca-cola-bottle/coca-cola-bottle'),
('Nguồn Ron 88 – Kaggle', 'https://www.kaggle.com/datasets/jihadakbr/water-bottle-defect-level-detection-dataset'),
('Kiểm tra và chia tập', 'src/data_audit.py; src/data_split.py; results/data_audit/summary.json; results/resplit/split_summary.json.'),
('Chuẩn bị và huấn luyện', 'src/data_preparation.py; src/training.py; configs/training.yaml; models/brand_model/best.json; models/defect_model/best.json.'),
('Đánh giá và số liệu', 'src/evaluation.py; results/evaluation/brand_test/metrics.json; results/defect_report/training/epoch_metrics.csv; results/defect_report/test/metrics.json; per_class_ap.csv; per_class_operating_metrics.csv.'),
('Ma trận và ảnh', 'results/defect_report/validation/confusion_matrix.csv; results/defect_report/test/confusion_matrix*.png; presentation/detailed_image_provenance.json; presentation/source_annotation_verification.json.'),
('Quy tắc kết luận', 'src/inspection_pipeline.py; src/image_processor.py; configs/annotation_coverage.yaml; cấu hình calibration trong dự án.'),
]

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def run(text: str, bold=False) -> str:
    prop = '<w:rPr><w:b/></w:rPr>' if bold else ''
    return f'<w:r>{prop}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def paragraph(text: str, style='Normal', bold=False) -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>{run(text, bold)}</w:p>'


def make_document() -> tuple[str, dict]:
    assert [x[0] for x in SPEECHES] == list(range(1, 20))
    spoken_words = sum(len(p.split()) for _, _, paras in SPEECHES for p in paras)
    # Vietnamese spaces usually separate syllables, so timing is explicitly approximate.
    duration_low, duration_high = round(spoken_words / 240), round(spoken_words / 190)
    parts = [paragraph('BÀI THUYẾT TRÌNH', 'Title'),
             paragraph('NHẬN DIỆN THƯƠNG HIỆU VÀ KIỂM ĐỊNH CHẤT LƯỢNG CHAI NƯỚC ĐÓNG CHAI', 'Subtitle'),
             paragraph('Bản lời nói chi tiết theo 19 slide PowerPoint – Detailed V2', 'Lead'),
             paragraph('Dành cho người nghe lần đầu tiếp xúc thị giác máy tính', 'Lead'),
             paragraph('Đối chiếu mã nguồn và kết quả lưu trong dự án ngày 09/12/2026.', 'Meta'),
             paragraph('Nội dung tập trung vào dữ liệu, mô hình, ý nghĩa chỉ số và kết quả. Không thêm trở lại phần giới thiệu hệ thống trong bài nói chính.', 'Normal'),
             paragraph('CÁCH SỬ DỤNG BẢN LỜI NÓI', 'Heading1'),
             paragraph('Các mục “Lời thuyết trình” là nội dung có thể nói trực tiếp. Tiêu đề slide và ghi chú điều phối giúp luyện tập, không cần đọc thành tiếng. Cách xưng hô dùng “nhóm em”; có thể đổi thành “em” nếu báo cáo cá nhân.'),
             paragraph(f'Bài nói chính có khoảng {spoken_words:,} đơn vị tách bằng khoảng trắng (tiếng Việt chủ yếu là âm tiết). Thời lượng đọc ước tính khoảng {duration_low}–{duration_high} phút ở nhịp 190–240 đơn vị/phút, chưa tính dừng chỉ hình và hỏi đáp. Đây là bản đầy đủ để hiểu và luyện nói, không phải cam kết thời lượng cố định.'),
             paragraph('Phần giải thích thuật ngữ được đặt ngay tại slide đầu tiên sử dụng để người nghe không cần có kiến thức trước. Khi trình bày đồ thị, nên chỉ trực tiếp đường Train/Validation, vạch Best Epoch và vùng ảnh đang nói đến. Các ví dụ tính toán giả định đều được gọi rõ là ví dụ minh họa.'),
             paragraph('Nếu chỉ có 20–25 phút, giữ lời mở đầu, dữ liệu và hạn chế; nói phần giải thích loss ở slide 8 và AP ở slide 9 một lần; rút gọn slide 10, 11 và 14. Không bỏ các phân biệt quan trọng: ảnh với khung, other_brand với unknown, Validation với Test, ngưỡng báo cáo với ngưỡng vận hành.'),
             paragraph('Các kết quả hiện là thăm dò do annotation và tính độc lập của dữ liệu chưa được xác minh đầy đủ. Không đọc “100% trên Test” thành “đúng với mọi sản phẩm”. Không trình bày thí nghiệm cross-brand, unknown hoặc ablation như đã hoàn tất.'),
             paragraph('BỐ CỤC THEO SLIDE', 'Heading2')]
    for a, b in [(1, 7), (8, 11), (12, 17), (18, 19)]:
        parts.append(paragraph(' • '.join(f'{n:02d}. {title}' for n, title, _ in SPEECHES if a <= n <= b), 'Small'))
    for n, title, paras in SPEECHES:
        parts.append(paragraph(f'SLIDE {n:02d} – {title}', 'Heading1'))
        parts.append(paragraph('Lời thuyết trình', 'Heading2'))
        parts.extend(paragraph(p) for p in paras)
    parts.extend([paragraph('PHỤ LỤC A – Câu hỏi và trả lời dự phòng', 'Heading1'),
                  paragraph('Dùng khi luyện tập hoặc trả lời sau bài nói; không cần đọc toàn bộ khi trình chiếu.', 'Meta')])
    for n, (q, a) in enumerate(QUESTIONS, 1):
        parts.extend([paragraph(f'{n}. {q}', 'Heading2'), paragraph(a)])
    parts.append(paragraph('PHỤ LỤC B – Tra nhanh thuật ngữ', 'Heading1'))
    for term, definition in GLOSSARY:
        parts.append(paragraph(term, 'Heading2'))
        parts.append(paragraph(definition))
    parts.append(paragraph('PHỤ LỤC C – Nguồn đối chiếu', 'Heading1'))
    for title, source in SOURCES:
        parts.append(paragraph(title, 'Heading2'))
        parts.append(paragraph(source, 'Small'))
    parts.append(paragraph('Ghi chú: tên lớp dùng trong bài nói thống nhất với cấu hình dự án. Hai hệ ID thương hiệu và lỗi là độc lập; checkpoint phân loại có thể lưu thứ tự nội bộ khác thứ tự trình bày, vì vậy mã nguồn lấy tên từ model.names thay vì áp đặt ID.', 'Small'))
    sect = '''<w:sectPr><w:headerReference w:type="default" r:id="rIdHeader"/>
    <w:footerReference w:type="default" r:id="rIdFooter"/>
    <w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1417" w:header="500" w:footer="500"/>
    <w:cols w:space="720"/><w:titlePg/></w:sectPr>'''
    xml = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="{W}" xmlns:r="{R}"><w:body>{"".join(parts)}{sect}</w:body></w:document>'
    return xml, {'slides': len(SPEECHES), 'spoken_paragraphs': sum(len(p) for _, _, p in SPEECHES), 'spoken_space_separated_units': spoken_words, 'approximate_minutes': [duration_low, duration_high], 'questions': len(QUESTIONS), 'output': str(OUTPUT)}


def build():
    document, summary = make_document()
    # Plain native Word text, editable in Word/LibreOffice; no HTML renamed as .docx.
    styles = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:styles xmlns:w="{W}"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="Arial" w:cs="Arial"/><w:sz w:val="25"/><w:lang w:val="vi-VN"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="130" w:line="300" w:lineRule="auto"/><w:widowControl/></w:pPr></w:pPrDefault></w:docDefaults>
    <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:pPr><w:jc w:val="both"/></w:pPr></w:style>
    <w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="1400" w:after="360"/><w:jc w:val="center"/></w:pPr><w:rPr><w:b/><w:color w:val="008F86"/><w:sz w:val="44"/></w:rPr></w:style>
    <w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="420"/><w:jc w:val="center"/></w:pPr><w:rPr><w:b/><w:color w:val="163449"/><w:sz w:val="34"/></w:rPr></w:style>
    <w:style w:type="paragraph" w:styleId="Lead"><w:name w:val="Lead"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="240"/><w:jc w:val="center"/></w:pPr><w:rPr><w:sz w:val="28"/></w:rPr></w:style>
    <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:keepLines/><w:pageBreakBefore/><w:spacing w:before="0" w:after="260"/><w:jc w:val="left"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:color w:val="008F86"/><w:sz w:val="32"/></w:rPr></w:style>
    <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="180" w:after="110"/><w:jc w:val="left"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:color w:val="163449"/><w:sz w:val="27"/></w:rPr></w:style>
    <w:style w:type="paragraph" w:styleId="Meta"><w:name w:val="Meta"/><w:basedOn w:val="Normal"/><w:rPr><w:i/><w:color w:val="566775"/><w:sz w:val="22"/></w:rPr></w:style>
    <w:style w:type="paragraph" w:styleId="Small"><w:name w:val="Small"/><w:basedOn w:val="Normal"/><w:pPr><w:jc w:val="left"/></w:pPr><w:rPr><w:sz w:val="21"/></w:rPr></w:style>
    </w:styles>'''
    content_types = '''<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/><Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/><Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>'''
    pkg_rel = '''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdDoc" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/><Relationship Id="rIdCore" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>'''
    doc_rel = '''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/><Relationship Id="rIdHeader" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/><Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/></Relationships>'''
    header = f'''<?xml version="1.0" encoding="UTF-8"?><w:hdr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:rPr><w:color w:val="566775"/><w:sz w:val="18"/></w:rPr><w:t>BOTTLE INSPECTION | Lời thuyết trình theo slide V2</w:t></w:r></w:p></w:hdr>'''
    footer = f'''<?xml version="1.0" encoding="UTF-8"?><w:ftr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>{run('Trang ')}<w:fldSimple w:instr="PAGE">{run('1')}</w:fldSimple></w:p></w:ftr>'''
    settings = f'''<?xml version="1.0" encoding="UTF-8"?><w:settings xmlns:w="{W}"><w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>'''
    now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    core = f'''<?xml version="1.0" encoding="UTF-8"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>Bài thuyết trình – Nhận diện thương hiệu và kiểm định chai nước</dc:title><dc:subject>Lời nói theo 19 slide Detailed V2; đối chiếu mã nguồn và báo cáo thật</dc:subject><dc:creator>Nhóm đồ án</dc:creator><dc:language>vi-VN</dc:language><dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created></cp:coreProperties>'''
    files = {'[Content_Types].xml': content_types, '_rels/.rels': pkg_rel, 'word/document.xml': document, 'word/styles.xml': styles, 'word/settings.xml': settings, 'word/_rels/document.xml.rels': doc_rel, 'word/header1.xml': header, 'word/footer1.xml': footer, 'docProps/core.xml': core}
    for value in files.values():
        ET.fromstring(value)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, 'w', zipfile.ZIP_DEFLATED) as archive:
        for filename, value in files.items():
            archive.writestr(filename, value.encode('utf-8'))
    with zipfile.ZipFile(OUTPUT) as archive:
        assert archive.testzip() is None
    summary['bytes'] = OUTPUT.stat().st_size
    summary['xml_parts_valid'] = True
    (OUTPUT.parent / 'speaking_script_validation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    build()

