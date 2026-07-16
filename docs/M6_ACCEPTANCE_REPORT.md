# M6 Windows 安装器与资产管理验收报告

状态：本机工程、构建与安装 smoke 通过；干净 VM 验收待人工执行。

已实现：冻结/开发/自定义安装根路径解析、builtin + installed 双根（内置优先）、安全 `.doropack`、模型导入/登记/校验/引用保护/安全移除、Gradio 资产管理区、Windows 单实例/空闲端口/浏览器/托盘/轮转日志、PyInstaller onedir、Inno per-user 安装器、升级/卸载保留策略、内容审计及可选 SignTool 钩子。

## 实际产物

- `build/windows/stage/DoroFill/DoroFill.exe`：20,251,285 bytes；SHA-256 `AE8EE13DCD6E522C58882CE40EDEE93AFC406C02AF9BD6320296AC66C978481A`；未签名。
- `release/DoroFill-Setup.exe`：138,471,759 bytes；SHA-256 `57580BB64A90A9AEB0524A146300D23CE001524AFA5F973C3C2C4587B4EBDD83`；未签名。
- 无签名证书，因此预计出现 SmartScreen“未知发布者”；构建脚本已预留 SignTool 签名和 `verify /pa /v` 钩子。

## 自动验收结果

- 无 GPU 单元测试：65 passed。
- PyInstaller windowed onedir 构建成功；Gradio、SafeHTTPX、Groovy 与托盘运行时数据已收集。
- 发布内容审计：通过；安装目录 3,583 个文件，模型权重只有批准的 Doro LoRA，大小和 SHA 匹配；不含 Animagine 基础模型、项目训练/测试/评测/生成素材或原始日志。
- 冻结安装目录启动：本地 HTTP 200。
- 最终 Inno 安装器：静默自定义目录安装 exit 0；已安装版无系统 Python 启动并返回 HTTP 200（164,772 bytes）；静默卸载 exit 0；默认保留用户日志目录。
- Git 发布边界：通过；没有跟踪模型、图片、日志、EXE、安装器或构建目录。

外部待验收：没有可用的干净 Windows 10/11 VM，因此默认 `%LOCALAPPDATA%` 安装、交互式自定义目录、覆盖升级保留完整用户资产、交互式卸载选择“删除所有数据”、SmartScreen 显示，以及真正无任何 Python 安装的机器仍须人工验证，不能以开发机 smoke 代替。
