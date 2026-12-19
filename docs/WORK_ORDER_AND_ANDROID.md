# 工单系统说明与安卓端开发需求文档

本文档基于当前后端实现编写，覆盖工单系统核心设计、Web 管理端与安卓端接口契约，以及安卓端开发需要实现的功能清单。

- 后端入口与路由：[server.py](../yolobase/api/server.py)
- SQLite 数据库与状态机：[db.py](../yolobase/db.py)
- 纯图像多模态识别（VLM）：[analyst.py](../yolobase/vlm/analyst.py)
- 默认服务地址：`http://<后端主机IP>:8080`（API 文档：`http://<后端主机IP>:8080/docs`）

---

## 一、工单系统概览

### 1.1 存储与数据隔离

- 数据库：SQLite（`data/traffic.db`，开启 `WAL` 与外键约束），已加入 `.gitignore`。
- 工单图片目录：`data/orderImg/`，已加入 `.gitignore`。
- 核心数据表：
  - `users`：账号与权限表（`id`、`account` 唯一且**创建后不可修改**、`name` 可编辑用户名、`role` 限定 `admin`/`user`、`password_hash` PBKDF2-HMAC-SHA256 哈希）。
  - `sessions`：登录会话表（仅保存 Token 的 SHA-256 摘要，默认有效期 24 小时）。
  - `work_orders`：工单主表（来源、位置、类型、等级、状态、现场图、当前处理人、最新处理结果、VLM 复核依据）。
  - `work_order_replies`：工作人员历次处理记录（支持退回重办后多次提交留痕）。
  - `work_order_events`：完整审计时间线（记录每次创建、分配、改派、提交、归档、退回、忽略、恢复、备注）。

> [!NOTE]
> 默认初始化账号（仅 `users` 表为空时自动写入，密码均为 `123456`）：
> - Web 管理端：`account=admin`，`name=管理员`，`role=admin`
> - 安卓端测试：`account=user`，`name=普通用户`，`role=user`

> [!IMPORTANT]
> **时间戳单位差异**：`users` / `sessions` 表的 `created_at`、`updated_at`、`expires_at` 为 **Unix 秒**；`work_orders`、`work_order_replies`、`work_order_events` 表中的所有时间字段均为 **Unix 毫秒**。

### 1.2 工单 5 状态流转

```mermaid
stateDiagram-v2
    [*] --> unassigned: VLM 识别创建 / 管理员手动创建
    unassigned --> pending: 管理员分配工作人员
    unassigned --> ignored: 管理员忽略
    pending --> pending: 管理员改派工作人员
    pending --> ignored: 管理员忽略
    pending --> processed: 安卓端本人提交处理结果（意见必填，0~9张图）
    processed --> archived: 管理员确认归档
    processed --> pending: 管理员退回重办（可附原因/改派）
    ignored --> unassigned: 管理员恢复为待分发
    archived --> [*]
```

| 状态值 | 中文 | 说明 |
|---|---|---|
| `unassigned` | 待分发 | 初始状态（手动创建时若管理员直接指定人员，会记录 `created`+`assigned` 并直接进入 `pending`） |
| `pending` | 待处理 | 已分配给某个 `role=user` 工作人员，等待安卓端处理 |
| `processed` | 已处理 | 工作人员已提交处理意见与照片，等待管理员确认 |
| `archived` | 已归档 | 终态，管理员确认后不可再修改、退回、忽略或备注 |
| `ignored` | 忽略 | 管理员标记忽略，可恢复为 `unassigned`（同时清空处理人） |

### 1.3 字段枚举

- **工单编号 `id`**：格式 `WO-YYYYMMDD-NNN`（如 `WO-20261219-001`）；接口路径参数同时兼容纯数字 `numeric_id`。
- **来源 `source`**：`ai_vlm`（多模态识别）、`manual`（人工）。
- **等级 `level`**：`high`（高）、`medium`（中）、`low`（低）。
- **类型 `type`**：
  - `collision` 车辆碰撞、`vehicle_fire` 车辆起火、`congestion` 交通拥堵、`pedestrian_intrusion` 行人闯入、`bad_weather` 恶劣天气、`vehicle_breakdown` 车辆抛锚、`stopped_vehicle` 异常停车、`road_debris` 道路障碍、`wrong_way` 车辆逆行、`stream_fault` 视频流故障、`manual` 人工上报、`other` 其他事故。
- **时间线动作 `timeline[].action`**：`created`（创建）、`assigned`（分配）、`reassigned`（改派）、`processed`（提交处理）、`archived`（确认归档）、`rejected`（退回重办）、`ignored`（忽略）、`restored`（恢复待分发）、`note`（备注）。

### 1.4 多模态（VLM）自动建单简要说明

- 在 `config.yaml` / `config.sandbox.yaml` 的 `vlm:` 配置块中开启（默认 `enabled: false`），API Key 优先读取环境变量 `YOLOEX_VLM_API_KEY`。
- 仅采集连续多帧**纯原始画面**发送至 OpenAI 兼容 `/chat/completions` 接口（不混入 YOLO 框或 TTC/DRAC 指标）。
- 执行流程：定时采样（默认 5s/路）→ 滑窗缓存（默认 5 帧）→ 初检（置信度 ≥ 0.85）→ 活跃去重 → 二次独立复核（“疑罪从无”）→ 抓拍帧保存至 `data/orderImg/` → 创建 `unassigned` 工单。

### 1.5 Web 管理端接口一览（仅限 `admin`）

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/api/v1/auth/login` | 管理员登录（`account + password`），设置 Cookie 并返回 Bearer Token |
| `POST` | `/api/v1/auth/logout` | 退出登录 |
| `GET` | `/api/v1/auth/me` | 获取当前管理员信息 |
| `GET/POST/PATCH/DELETE` | `/api/v1/users`、`/api/v1/users/{id}` | 人员账号 CRUD（`account` 创建后不可修改） |
| `GET` | `/api/v1/staff` | 获取可分配工作人员列表（`role=user` 及各自待处理工单数） |
| `GET` | `/api/v1/work-orders` | 工单列表（支持 `status`/`level`/`type`/`source`/`q`/`limit`） |
| `GET` | `/api/v1/work-orders/stats` | 工单统计与 `rev` 版本号 |
| `GET` | `/api/v1/work-orders/{id}` | 工单详情 |
| `POST` | `/api/v1/work-orders` | 手动创建工单 |
| `POST` | `/api/v1/work-orders/{id}/dispatch` | 分配 / 改派工作人员 |
| `POST` | `/api/v1/work-orders/{id}/archive` | 已处理 → 已归档 |
| `POST` | `/api/v1/work-orders/{id}/reject` | 已处理 → 待处理（可附退回理由及改派） |
| `POST` | `/api/v1/work-orders/{id}/ignore` | 待分发 / 待处理 → 忽略 |
| `POST` | `/api/v1/work-orders/{id}/restore` | 忽略 → 待分发 |
| `POST` | `/api/v1/work-orders/{id}/note` | 追加备注（已归档禁止） |
| `POST` | `/api/v1/uploads/images` | 管理员上传现场图片（`multipart/form-data`，字段 `files`，1~9 张） |
| `GET` | `/api/v1/vlm/status` | 查询 VLM 服务状态 |

---

## 二、安卓端接口契约（仅限 `role=user` 工作人员）

**鉴权方式**：登录接口不写入 Cookie，只返回 Token；除登录接口外，**所有请求（含图片加载）都必须在 HTTP Header 中携带**：

```http
Authorization: Bearer <token>
```

> [!WARNING]
> **角色隔离**：`admin` 账号调用 `/api/v1/mobile/login` 会返回 `403`；`user` 账号的 Token 也无法调用任何 Web 管理端接口（返回 `403`），且仅可查询、查看和处理 `assignee_user_id == 本人 id` 的工单。

### 2.1 登录与会话

| 接口 | 请求 | 成功响应 (`200`) | 常见错误 |
|---|---|---|---|
| `POST /api/v1/mobile/login` | `{"account":"user","password":"123456"}` | `{"token":"...","expires_at":1797750000,"user":{...}}` | `401` 账号或密码错误；`403` 非 `user` 账号 |
| `GET /api/v1/mobile/me` | Bearer Header | `{"id":2,"account":"user","name":"普通用户","role":"user","created_at":...,"updated_at":...}` | `401` 未登录/过期；`403` 权限不符 |
| `POST /api/v1/mobile/logout` | Bearer Header | `{"status":"ok"}` | — |

### 2.2 我的工单列表

- `GET /api/v1/mobile/work-orders?status=<可选>&limit=200`
  - `status` 可选值：`pending`、`processed`、`archived`、`ignored`、`open`（未归档）；不传则返回分配给本人的全部工单（按创建时间倒序）。
  - `limit` 范围 `1..500`，默认 `200`。
- 响应 (`200`)：
  ```json
  {
    "items": [ { /* WorkOrder 对象，结构见下文 */ } ],
    "total": 1,
    "rev": 5
  }
  ```

### 2.3 工单详情

- `GET /api/v1/mobile/work-orders/{work_order_id}`
- 常见错误：`401` 未登录、`403` 工单未分配给本人、`404` 工单不存在。
- 返回对象字段说明：

```json
{
  "id": "WO-20261219-001",
  "numeric_id": 1,
  "event_id": "evt_cam01_1797667511000",
  "source": "ai_vlm",
  "type": "collision",
  "level": "high",
  "status": "pending",
  "title": "北快速西入口 识别到车辆碰撞",
  "description": "第二车道两车追尾",
  "camera_id": "cam01",
  "camera_name": "北快速西入口",
  "road_id": "R_NW_01",
  "road_name": "北快速路西入口段",
  "scene_images": ["/api/v1/order-images/incident_cam01_20261219_120000_abcd1234.jpg"],
  "assignee_user_id": 2,
  "assignee_account": "user",
  "assignee": "普通用户",
  "process_message": "",
  "process_images": [],
  "vlm_confidence": 0.92,
  "vlm_verify_reason": "连续帧中两车持续静止且接触明显",
  "vlm_evidence_location": "画面中央第二车道",
  "created_at": 1797667511000,
  "assigned_at": 1797667520000,
  "processed_at": null,
  "archived_at": null,
  "updated_at": 1797667520000,
  "replies": [
    {
      "id": 1,
      "user_id": 2,
      "user_account": "user",
      "user_name": "普通用户",
      "message": "现场已疏导完毕",
      "images": ["/api/v1/order-images/mobile-u2-xxxx.jpg"],
      "created_at": 1797667800000
    }
  ],
  "timeline": [
    {
      "t": 1797667511000,
      "action": "created",
      "by": "多模态识别系统",
      "by_account": "system",
      "note": "多模态识别自动创建（置信度 0.92）"
    }
  ]
}
```

### 2.4 上传处理照片

- `POST /api/v1/mobile/uploads/images`
- 请求类型：`multipart/form-data`，表单字段名固定为 **`files`**（多张图片重复追加同名字段）。
- 限制规则：
  - 单次 **1 ~ 9 张**（超过 9 张或为空返回 `400`）。
  - 单张大小 **≤ 10 MB**（超出返回 `413`）。
  - 仅支持 MIME：`image/jpeg`、`image/png`、`image/webp`、`image/gif`（其他返回 `415`）。
- 响应 (`200`)：
  ```json
  {
    "urls": [
      "/api/v1/order-images/mobile-u2-3f9a1c....jpg",
      "/api/v1/order-images/mobile-u2-7b2e8d....png"
    ]
  }
  ```

### 2.5 提交处理结果（待处理 → 已处理）

- `POST /api/v1/mobile/work-orders/{work_order_id}/complete`
- 请求体：
  ```json
  {
    "process_message": "现场车辆已移至应急车道，交通恢复正常。",
    "process_images": ["/api/v1/order-images/mobile-u2-3f9a1c....jpg"]
  }
  ```
- 校验规则：
  - `process_message`：**必填**（去除首尾空格后不可为空，最长 2000 字）。
  - `process_images`：**可选**（0 ~ 9 张 URL）。
  - 仅本人被分配、且当前状态为 `pending` 的工单允许提交。
- 错误码：`400`（意见为空 / 照片 > 9 张 / 工单不是 `pending`）、`401`（未登录）、`403`（非本人负责）、`404`（工单不存在）。

### 2.6 查看工单图片

- `GET /api/v1/order-images/{filename}`
- 必须带 `Authorization: Bearer <token>` Header；仅 `admin`、该工单当前被分配工作人员或该图片上传者本人可访问。
- 响应为原始图片字节流（`Cache-Control: private, max-age=300`）。

---

## 三、安卓端开发详细功能需求

### 3.1 模块 1：登录、服务器配置与会话管理

1. **登录页**
   - inputs：账号（`account`）、密码（`password`，带显隐切换）、登录按钮。
   - 提供“服务器地址”设置入口（例如默认 `http://192.168.5.x:8080`，便于局域网联调切换）；若后端为 HTTP，需在 `AndroidManifest.xml` / `network_security_config.xml` 中配置明文流量许可（仅限测试/内网环境）。
   - 错误提示区分：`401`（账号或密码错误）、`403`（仅工作人员账号可登录移动端）、网络超时/不可达。
2. **Token 持久化与自动登录**
   - 使用 `EncryptedSharedPreferences` 或 Android Keystore 安全存储 `token`、`expires_at` 及当前用户信息。
   - 启动页（Splash）读取本地 Token，若存在则调用 `GET /api/v1/mobile/me` 校验：有效直接进入首页，无效/过期清除本地 Token 并跳回登录页。
3. **全局 401 拦截器**
   - OkHttp 拦截器统一为所有请求（含图片加载器）注入 `Authorization: Bearer <token>`。
   - 任意业务接口返回 `401`（管理员重置密码、变更角色或会话过期会立即触发撤销），自动清空登录态并弹提示返回登录页。
4. **退出登录**
   - 调用 `POST /api/v1/mobile/logout` 后清理本地 Token、图片内存缓存及页面栈。

### 3.2 模块 2：我的工单列表页（首页）

1. **状态分栏（Tab）**
   - `待处理 (pending)`（默认 Tab，需优先处理）
   - `已处理 (processed)`（已提交，等待管理员确认归档）
   - `已归档 (archived)`
   - `全部`（可选增加 `忽略 (ignored)` 过滤，用于查看曾分配但被管理员忽略的单子）
2. **列表卡片信息**
   - 工单编号（`id`）、标题（`title`）、类型中文标签（`type`）、等级色标（高=红 / 中=橙 / 低=青）、来源标签（`多模态识别` / `人工`）。
   - 点位与路段名称（`camera_name` / `road_name`）、创建时间或更新时间（注意输入为**毫秒**时间戳）。
   - **退回标识**：当 `status == "pending"` 且 `timeline` 最新一条 `action == "rejected"` 时，卡片高亮显示 **`退回重办`** 标签及退回原因摘要（`note`），提醒工作人员重点查看。
3. **刷新与新工单感知**
   - 支持下拉刷新与空状态/网络失败重试态。
   - 推荐前后台定时轻量轮询 `GET /api/v1/mobile/work-orders`（例如每 15~30 秒），对比返回体中的 `rev` 字段：有变化时更新列表并给出新工单/退回红点或通知提示。

### 3.3 模块 3：工单详情页

1. **基础信息区**
   - 展示工单编号、状态标签、优先级标签、来源、类型、点位/摄像头编号与名称、所属路段、创建/分配/处理/归档时间（毫秒格式化为 `yyyy-MM-dd HH:mm:ss`）。
   - 展示完整问题描述 `description`。
2. **多模态识别信息区**（仅 `source == "ai_vlm"` 时显示）
   - 展示置信度百分比（`vlm_confidence * 100%`）、证据位置（`vlm_evidence_location`）、复核理由（`vlm_verify_reason`）。
3. **现场照片区（`scene_images`）**
   - 网格展示缩略图，点击支持全屏放大/双指缩放/左右滑动预览。
   - **技术注意**：Coil / Glide 必须复用带 `Authorization: Bearer <token>` 拦截器的 OkHttpClient，否则请求 `/api/v1/order-images/...` 会报 `401`。
4. **历次处理记录区（`replies`）**
   - 按时间倒序展示工作人员历次提交的意见与照片（点击放大），退回重办后可清晰对照之前的提交内容。
5. **处置时间线区（`timeline`）**
   - 倒序展示全流程节点（操作类型中文标签、操作人 `by`、时间 `t`、备注 `note`），特别是管理员的分配说明与退回重办理由。
6. **底部操作栏**
   - 仅当 `status == "pending"` 时显示 **“提交处理结果”** 主按钮；其他状态为只读查阅。

### 3.4 模块 4：处理结果提交页（待处理 → 已处理）

1. **处理意见输入（必填）**
   - 多行输入框，实时字数统计（上限 `2000` 字符）。
   - 提交前前端做 `trim()` 非空校验。
2. **现场照片选择与拍照（可选，0 ~ 9 张）**
   - 支持**相机拍照**（Android 7+ 使用 `FileProvider`）和**相册多选**（优先使用系统 Photo Picker，兼容 Android 13+ 媒体权限 `READ_MEDIA_IMAGES` 与旧版存储权限）。
   - 展示已选数量 `N/9`、缩略图网格、单张删除按钮、点击放大预览；达到 9 张时禁用添加按钮。
   - 上传前做**客户端图片压缩**（如长边限制 1920px、JPEG 质量 80~85%，校正 EXIF 旋转角），确保单张远小于 10 MB 并显式携带正确的 MIME Type（`image/jpeg`、`image/png`、`image/webp`、`image/gif`）。
3. **两步提交流程与容错**
   - 弹出二次确认弹窗后执行：
     1. 若选了照片：先调用 `POST /api/v1/mobile/uploads/images`（字段名 `files`），显示上传进度并拿到 `urls`。
     2. 再调用 `POST /api/v1/mobile/work-orders/{id}/complete` 提交 `process_message` 和 `process_images`。
   - **幂等与防丢稿**：提交期间锁定按钮防重复点击；若上传或提交失败，**保留已输入的文字意见与已选照片**（已上传成功的图片 URL 可缓存复用，避免重复上传浪费流量），提示具体错误并支持一键重试。
   - 提交成功后提示“已提交，等待管理员确认归档”，刷新工单详情并返回列表（对应工单自动从 `待处理` 移至 `已处理`）。

### 3.5 模块 5：个人中心页

- 展示当前登录工作人员姓名（`name`）、账号（`account`）、用户 ID、角色（工作人员）、当前待处理工单数。
- 显示当前连接的后端服务地址与 App 版本号。
- 提供“退出登录”按钮。

> [!NOTE]
> 当前后端**未开放**移动端自助注册、自助修改密码接口；账号新增、用户名修改、密码重置统一由 Web 管理端“人员管理”页面操作。若后续需要工作人员自助改密，可在后端补充 `POST /api/v1/mobile/change-password`。

---

## 四、安卓端异常处理清单

| 场景 | HTTP 状态码 | 建议处理 |
|---|---|---|
| 未登录 / Token 过期 / 密码或角色被管理员变更 | `401` | 清理本地 Token，提示“登录已过期，请重新登录”，跳转登录页 |
| 管理员账号误登移动端 / 访问他人未分配工单 | `403` | 给出明确权限提示；详情页 `403` 返回列表并刷新 |
| 工单不存在或图片已缺失 | `404` | 列表刷新剔除该条；图片显示占位裂图图标 |
| 提交意见为空 / 照片超 9 张 / 工单已被管理员忽略或处理 | `400` | 弹出后端 `detail` 提示；状态冲突时重新拉取详情 |
| 单张图片超过 10 MB | `413` | 提示压缩或重新选择更小的图片 |
| 图片格式不支持 | `415` | 提示仅支持 JPG / PNG / WebP / GIF |
| 弱网 / 超时 / 断网 | 网络异常 | 保留草稿状态与照片选择，允许重试 |
| 连续拍照/选图后被系统回收 | 进程恢复 | 建议使用 `SavedStateHandle` 或临时目录保存草稿意见与照片路径 |

---

## 五、联调验证建议流程

1. 启动后端与 Web 管理端（`.\start_system.ps1`），用 `admin` / `123456` 登录 Web 端。
2. 在 Web 端“人员管理”使用默认 `user` 账号（或新建测试 `role=user` 账号）。
3. 在 Web 端“工单中心”手动新建一条测试工单（上传 1 张现场图），分配给该工作人员，确认状态变为 **`待处理`**。
4. 在安卓端用该工作人员 `account + 123456` 登录，验证：
   - 能看到该工单且正常加载带鉴权的现场图；
   - 其他 `user` 账号看不到该工单、直调详情与图片均返回 `403`；
   - 分别测试“仅填意见无照片提交”与“意见 + 多张照片（≤9）提交”，确认工单变为 **`已处理`**。
5. 回到 Web 端“工单中心”验证：
   - 先执行一次 **`退回重办`** 并填写退回理由，确认安卓端重新回到 `待处理` 并能看到退回理由及上一条处理记录；
   - 再次在安卓端提交后，Web 端点击 **`确认归档`**，确认终态变为 **`已归档`**，安卓端变为只读。
