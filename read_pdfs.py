import PyPDF2
import os

def extract_pdf_text(pdf_path, max_pages=50):
    """提取PDF文本内容"""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            num_pages = min(len(pdf_reader.pages), max_pages)
            for page_num in range(num_pages):
                page = pdf_reader.pages[page_num]
                text += f"\n--- 第 {page_num + 1} 页 ---\n"
                text += page.extract_text()
            return text
    except Exception as e:
        return f"Error reading {pdf_path}: {str(e)}"

# 定义要阅读的PDF文件
pdf_files = [
    "翻译A Machine Learning Approach to Volatility JFE_translated.pdf",
    "翻译A hybrid econometrics and machine learning based modeling of realized volatility of natural gas CE_translated.pdf",
    "翻译Modeling and forecasting stock return volatility using  the HAR GARCH JFM_translated.pdf",
    "翻译Prediction of realized volatility and implied volatility indices using AI and machine learning A review IRFA_translated.pdf",
    "中国碳排放权交易价格预测_刘敬.pdf",
    "中国贵金属期货市场的波动率预测——基于梯度提升树模型和可解释性工具的融合研究_冯凌秉.pdf",
    "谁是驱动中国原油期货价格波动的关键信息__马嫣然.pdf"
]

# 逐个提取并保存
for pdf_file in pdf_files:
    pdf_path = os.path.join("c:\\Users\\Roxy\\Desktop\\辅修毕业论文", pdf_file)
    if os.path.exists(pdf_path):
        print(f"\n{'='*80}")
        print(f"正在读取: {pdf_file}")
        print(f"{'='*80}")
        text = extract_pdf_text(pdf_path, max_pages=100)
        # 保存到文本文件
        output_file = pdf_file.replace('.pdf', '.txt')
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"已保存到: {output_file}")
        # 打印前3000字符作为预览
        print(text[:3000])
    else:
        print(f"文件不存在: {pdf_file}")
