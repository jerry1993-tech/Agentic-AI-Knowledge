# AgentScope 框架速记

AgentScope 提供多智能体管道 TeamPipeline，用于把多个角色按目标编排成协作流水线。

上下文压缩由 ContextConfig 控制：当 token 数超过 trigger_ratio 阈值时，自动把旧对话总结成摘要。

向量检索使用 Milvus 3.0.2 standalone（Docker 部署），pymilvus 通过 gRPC 写入独立的 Milvus 服务，而非本地 .db 文件。

运行时状态注入 InjectionConfig 会把当前时间、任务状态写入上下文，帮助模型对齐进度。
