import os

def load_file_to_dict(filename):
    """Load file thành dictionary {image_name: license_plate}"""
    data = {}
    if not os.path.exists(filename):
        print(f"[ERROR] Khong tim thay file: {filename}")
        return data
    
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.strip()
        if ': ' in line:
            parts = line.split(': ', 1)
            image_name = parts[0]
            license_plate = parts[1] if len(parts) > 1 else ""
            data[image_name] = license_plate
    
    return data

def normalize_license_plate(license_plate):
    """Loại bỏ dấu gạch ngang để so sánh chỉ ký tự và số"""
    return license_plate.replace('-', '').strip()

def compare_accuracy(groundtruth_file, predictions_file, output_file="accuracy_report.txt"):
    """So sánh groundtruth vs predictions và tính accuracy"""
    print("[INFO] Dang so sanh groundtruth vs predictions...")
    
    # Load dữ liệu
    gt_data = load_file_to_dict(groundtruth_file)
    pred_data = load_file_to_dict(predictions_file)
    
    if not gt_data:
        print(f"[ERROR] Khong the load groundtruth file: {groundtruth_file}")
        return
    
    if not pred_data:
        print(f"[ERROR] Khong the load predictions file: {predictions_file}")
        return
    
    # Tìm common images
    common_images = set(gt_data.keys()) & set(pred_data.keys())
    
    if not common_images:
        print("[ERROR] Khong co anh nao chung giua 2 file!")
        return
    
    print(f"[INFO] So anh chung: {len(common_images)}")
    print(f"[INFO] Groundtruth: {len(gt_data)} anh")
    print(f"[INFO] Predictions: {len(pred_data)} anh")
    
    # So sánh
    correct = 0
    total = len(common_images)
    errors = []
    
    for image_name in common_images:
        gt_plate = gt_data[image_name].strip()
        pred_plate = pred_data[image_name].strip()
        
        # Normalize - loại bỏ dấu gạch ngang để so sánh
        gt_normalized = normalize_license_plate(gt_plate)
        pred_normalized = normalize_license_plate(pred_plate)
        
        if gt_normalized == pred_normalized:
            correct += 1
        else:
            errors.append({
                'image': image_name,
                'groundtruth': gt_plate,
                'prediction': pred_plate,
                'gt_normalized': gt_normalized,
                'pred_normalized': pred_normalized
            })
    
    # Tính accuracy
    accuracy = (correct / total) * 100 if total > 0 else 0
    
    # Ghi báo cáo
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("===== ACCURACY REPORT =====\\n")
        f.write(f"Tong so anh: {total}\\n")
        f.write(f"Dung: {correct}\\n") 
        f.write(f"Sai: {len(errors)}\\n")
        f.write(f"Accuracy: {accuracy:.2f}%\\n\\n")
        
        f.write("===== CHI TIET LOI =====\\n")
        for i, error in enumerate(errors[:50]):  # Chỉ ghi 50 lỗi đầu tiên
            f.write(f"{i+1}. {error['image']}\\n")
            f.write(f"   Groundtruth: '{error['groundtruth']}' -> '{error['gt_normalized']}'\n")
            f.write(f"   Prediction:  '{error['prediction']}' -> '{error['pred_normalized']}'\n")
            f.write("\\n")
        
        if len(errors) > 50:
            f.write(f"... va {len(errors) - 50} loi khac\\n")
    
    # In kết quả
    print(f"\\n===== KET QUA =====")
    print(f"Tong so anh: {total}")
    print(f"Dung: {correct}")
    print(f"Sai: {len(errors)}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"\\nBao cao chi tiet: {output_file}")
    
    # In một vài lỗi mẫu
    if errors:
        print(f"\\n===== 5 LOI DAU TIEN =====")
        for i, error in enumerate(errors[:5]):
            print(f"{i+1}. {error['image']}")
            print(f"   GT: '{error['groundtruth']}' -> '{error['gt_normalized']}'")
            print(f"   PR: '{error['prediction']}' -> '{error['pred_normalized']}'")

def main():
    groundtruth_file = "groundtruth_2hang.txt"
    predictions_file = "predictions_2hang.txt" 
    output_file = "accuracy_report.txt"
    
    compare_accuracy(groundtruth_file, predictions_file, output_file)

if __name__ == "__main__":
    main()