# 参与贡献 (Contributing to epigraphy-kit)

[English](CONTRIBUTING.md) | **简体中文**

感谢您对 `epigraphy-kit` 的关注与贡献！

## 开发环境搭建

推荐使用 [uv](https://docs.astral.sh/uv/) 快速创建可复现的测试环境：

```bash
git clone https://github.com/dx-li/epigraphy-kit.git
cd epigraphy-kit
uv run --with pytest pytest -v
```

也可以使用标准 `pip`：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## 贡献规范

- **保持测试完全离线且自包含**：单元测试必须通过合成图像或模拟 HTTP opener 构造数据，请勿提交受版权保护的扫描件、私人文物照片或依赖外网的测试用例。
- **尊重公共古籍与古文字 API**：新增外部语料适配器时，请务必实现本地磁盘缓存、合理的请求间隔限速以及明确的 `User-Agent`。
- **类型注解与文档字符串**：所有公开函数和 dataclass 均应提供清晰的类型标注，并在 docstring 中说明参数单位或尺度含义。
- **跨平台路径与中文字体兼容**：切勿硬编码单一操作系统的字体路径，请统一使用 `epigraphy_kit.sheets.load_label_font` 以保证在 macOS / Linux / Windows 下正常渲染。

## 提交流程

1. Fork 本仓库并创建功能分支（`git checkout -b feat/my-feature`）。
2. 为您的改动补充或更新单元测试。
3. 确认完整测试套件通过（`pytest -v`）。
4. 发起 Pull Request，简明说明改动动机与验证结果。
