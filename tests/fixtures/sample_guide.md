# Kiến trúc Hệ thống Hải Đăng

Tài liệu mô tả tổng quan hệ thống nội bộ Hải Đăng dùng cho đội kỹ thuật Việt Nam.
Cụm chữ chuẩn hóa NFD: Tiếng Việt có dấu <<<CHUNK>>> đã được làm sạch.

## Lưu trữ Dữ liệu

Dịch vụ sử dụng bảng cấu hình chuẩn và không coi dòng `#` bên trong code block là tiêu đề.

```bash
# comment trong code bash
## không phải tiêu đề
export DB_HOST=tidb.internal
```

~~~python
# comment trong code python
def healthcheck():
    return True
~~~

### Bảng thông số dịch vụ

| Dịch vụ | Cổng | SLA (ms) | Ghi chú |
| --- | --- | --- | --- |
| api-gateway | 8000 | 120 | Điểm vào chính |
| auth-core | 8001 | 80 | Xác thực JWT nội bộ |
| index-worker | 8002 | 500 | Xử lý tài liệu PDF |
| graph-query | 8003 | 250 | Truy xuất đồ thị tri thức |
| billing-svc | 8004 | 180 | Quản lý hạn mức gọi API |
| notify-svc | 8005 | 300 | Gửi thông báo sự cố |
| audit-log | 8006 | 200 | Lưu vết truy cập |
| metric-agg | 8007 | 400 | Tổng hợp chỉ số Prometheus |
| backup-mgr | 8008 | 900 | Sao lưu định kỳ hàng đêm |
| search-cache | 8009 | 40 | Cache truy vấn Redis |
| scheduler | 8010 | 350 | Chạy tác vụ nền định kỳ |
| report-gen | 8011 | 600 | Xuất báo cáo tổng hợp |
