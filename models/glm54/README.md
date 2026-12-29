# GLM-5.4 新增模型逻辑

已有实现继续留在原有入口，新模型专用 Python 实现放在此目录。新增设备算子使用 operators/算子名/op.json 和 register/，定义 name 与 kind（vec、cube 或 mix）。构建仅从固定提交读取，禁止覆盖已有注册名。真实加载、输出和可信融合规则均要验证。
