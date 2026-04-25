# Crate API Reference — For Training Data Generation

This file contains VERIFIED API signatures extracted from actual source code.
Sub-agents generating training data MUST only use APIs listed here.

---

## Axum (0.7+)

### Router
```rust
Router::new() -> Router
  .route(path: &str, method_router) -> Self
  .nest(path: &str, router: Router) -> Self
  .merge(other: Router) -> Self
  .layer(layer: L) -> Self
  .with_state(state: S) -> Router
  .fallback(handler: H) -> Self
  .into_make_service() -> IntoMakeService

// Method routing:
axum::routing::get(handler) -> MethodRouter
axum::routing::post(handler) -> MethodRouter
axum::routing::put(handler) -> MethodRouter
axum::routing::delete(handler) -> MethodRouter
axum::routing::patch(handler) -> MethodRouter
```

### Extractors (implement FromRequest or FromRequestParts)
```rust
Path<T>           // URL path params: Path((id,)): Path<(u32,)>
Query<T>          // Query string: Query(params): Query<MyParams>
Json<T>           // JSON body: Json(body): Json<CreateUser>
State<S>          // App state: State(db): State<AppState>
Extension<T>      // Request extensions
Form<T>           // Form data
Multipart         // Multipart upload
HeaderMap         // All headers
TypedHeader<T>    // Typed header extraction

// Custom extractor traits:
trait FromRequestParts<S> {
    type Rejection: IntoResponse;
    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection>;
}
trait FromRequest<S> {
    type Rejection: IntoResponse;
    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection>;
}
// RULE: Body-consuming extractor (Json, Form, etc.) must be LAST in handler args
```

### Responses
```rust
// These implement IntoResponse:
Json<T>                        // JSON response
Html<T>                        // HTML response
StatusCode                     // Just a status code
String / &str                  // Plain text
Redirect::to(uri)              // Redirect
Redirect::permanent(uri)
(StatusCode, Json<T>)          // Tuple: status + body
(StatusCode, String)           // Tuple: status + text
Response<Body>                 // Full response
```

### Middleware
```rust
// Function-based (preferred):
use axum::middleware;
async fn my_middleware(req: Request, next: middleware::Next) -> impl IntoResponse {
    // before
    let response = next.run(req).await;
    // after
    response
}
router.layer(middleware::from_fn(my_middleware))

// Tower layers also work:
router.layer(tower_http::trace::TraceLayer::new_for_http())
```

### Handler signature pattern
```rust
async fn handler(
    State(state): State<AppState>,  // FromRequestParts extractors first
    Path(id): Path<u32>,
    Json(body): Json<MyBody>,       // Body extractor LAST
) -> impl IntoResponse {
    // return StatusCode, Json, String, etc.
}
```

---

## Leptos (0.7+)

### Signals
```rust
// Current (0.7+):
let (count, set_count) = signal(0);         // Preferred
let count = RwSignal::new(0);               // Read + write in one
count.get()                                  // Read
set_count.set(5)                             // Write
set_count.update(|n| *n += 1)               // Mutate

// DEPRECATED (0.6):
let (count, set_count) = create_signal(0);  // Still works but deprecated
```

### Components
```rust
#[component]
fn MyComponent(
    name: String,
    #[prop(optional)] class: &'static str,
    #[prop(default = 42)] count: i32,
) -> impl IntoView {
    view! {
        <div class=class>
            <p>{name}</p>
            <p>{count}</p>
        </div>
    }
}
```

### view! macro
```rust
view! {
    <div class="my-class">
        <button on:click=move |_| set_count.update(|n| *n += 1)>
            "Count: " {move || count.get()}
        </button>
        <Show when=move || count.get() > 5 fallback=|| view! { <p>"Low"</p> }>
            <p>"High"</p>
        </Show>
        <For
            each=move || items.get()
            key=|item| item.id
            children=move |item| view! { <li>{item.name}</li> }
        />
    </div>
}
```

### Resources & Server Functions
```rust
// Server function:
#[server(GetPosts, "/api")]
pub async fn get_posts() -> Result<Vec<Post>, ServerFnError> {
    // runs on server only
    Ok(db::get_posts().await?)
}

// Resource (async data loading):
let posts = Resource::new(|| (), |_| get_posts());
// or: let posts = Resource::new(move || query.get(), |q| fetch_data(q));

// Suspense for loading states:
view! {
    <Suspense fallback=move || view! { <p>"Loading..."</p> }>
        {move || posts.get().map(|data| match data {
            Ok(posts) => view! { <PostList posts/> }.into_any(),
            Err(e) => view! { <p>{e.to_string()}</p> }.into_any(),
        })}
    </Suspense>
}
```

### Context
```rust
provide_context(my_value);
let val = use_context::<MyType>().expect("context not found");
```

---

## Rig

### Provider Clients
```rust
// REQUIRED: bring trait methods into scope (or use rig::prelude::*).
//   use rig::client::ProviderClient;       // for .from_env() / .from_api_key()
//   use rig::client::CompletionClient;     // for client.agent() and client.completion_model()
//   use rig::client::EmbeddingsClient;     // for client.embedding_model()
//   use rig::client::TranscriptionClient;  // for client.transcription_model()
//   // Or simply: use rig::prelude::*;     // brings in all of the above + more

use rig::prelude::*;
use rig::providers::openai;
let client = openai::Client::from_env();     // Uses OPENAI_API_KEY env var

// Anthropic:
use rig::providers::anthropic;
let client = anthropic::ClientBuilder::new("api-key")
    .anthropic_version("2023-06-01")
    .build();
```

### Agent Building
```rust
let agent = client.agent("gpt-4o")
    .preamble("You are a helpful assistant.")
    .temperature(0.7)
    .max_tokens(1024)
    .build();

let response = agent.prompt("Hello").await?;
```

### Tool Trait (manual implementation, NO #[tool] macro)
```rust
// CANONICAL IMPORT PATHS — use these EXACTLY. Wrong paths cause E0603 / E0432.
//   use rig::tool::Tool;                       // Tool trait lives in rig::tool
//   use rig::completion::ToolDefinition;       // ToolDefinition lives in rig::completion
//                                              // (NOT rig::tool::ToolDefinition — that path is private)
use rig::tool::Tool;

struct MyTool;

impl Tool for MyTool {
    const NAME: &'static str = "my_tool";
    type Error = MyError;
    type Args = MyArgs;       // must impl Deserialize
    type Output = MyOutput;   // must impl Serialize

    async fn definition(&self, _prompt: String) -> ToolDefinition {
        ToolDefinition {
            name: "my_tool".to_string(),
            description: "Does something".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "input": { "type": "string" } }
            }),
        }
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        // implementation
    }
}

// Use with agent:
let agent = client.agent("gpt-4o")
    .preamble("...")
    .tool(MyTool)
    .build();
```

### Embeddings & Vector Store
```rust
// CANONICAL IMPORT PATHS:
//   use rig::vector_store::in_memory_store::InMemoryVectorStore;
//                                              // NOT rig::vector_store::InMemoryVectorStore
//                                              // NOT rig::embeddings::InMemoryVectorStore
//   use rig::embeddings::EmbeddingsBuilder;
//   use rig::client::EmbeddingsClient;          // for client.embedding_model() (also in prelude)

// Both the Embed trait and the Embed derive macro are re-exported at `rig::Embed`
// (rig-core/src/lib.rs lines 143 + 149: `pub use embeddings::Embed;` and
// `pub use rig_derive::{Embed, rig_tool as tool_macro};`).
// The official rig examples (gemini_embeddings, together_embeddings,
// voyageai_embeddings) all import via `use rig::Embed;` — this is the
// canonical, idiomatic path. `use rig_derive::Embed` also works but is
// not idiomatic in user code.
use rig::Embed;

#[derive(Embed, Debug)]
struct Article {
    #[embed]
    title: String,
    #[embed]
    body: String,
}

let embedding_model = client.embedding_model("text-embedding-3-small");

let embeddings = EmbeddingsBuilder::new(embedding_model.clone())
    .document("doc1")?
    .document("doc2")?
    .build()
    .await?;

let store = InMemoryVectorStore::from_documents(embeddings);
let index = store.index(embedding_model);

// Search:
let results = index.top_n("query", 3).await?;
```

### Extractor (Structured Output)
```rust
// Build an extractor for a Deserialize + JsonSchema type:
let extractor = client.extractor::<MyStruct>("gpt-4o")
    .preamble("Extract structured data.")
    .build();

let result: MyStruct = extractor.extract("Some text to extract from").await?;
// Also: extract_with_chat_history(), extract_with_usage()
```

### Streaming
```rust
use rig::streaming::{StreamingChat, stream_to_stdout};
use rig::completion::message::Message;

// Stream a chat response:
let stream = agent.stream_chat("Hello", vec![
    Message::user("Previous question"),
    Message::assistant("Previous answer"),
]).await?;

// Print stream to stdout:
stream_to_stdout(&agent, &mut stream).await?;
```

### Pipeline
```rust
use rig::pipeline::{self, Op, TryOp};

// Build a pipeline with chained operations:
let pipeline = pipeline::new()
    .chain(op1)
    .chain(op2)
    .map_ok(|result| transform(result));

// Parallel execution:
use rig::parallel;
let parallel_pipeline = pipeline::new()
    .chain(parallel!(op_a, op_b, op_c));

// Also: try_parallel! for fallible operations
```

### Message Constructors
```rust
use rig::completion::message::Message;

Message::user("Hello")
Message::assistant("Response text")
Message::assistant_with_id("id", "Response text")
```

### RAG (Retrieval Augmented Generation)
```rust
let rag_agent = client.agent("gpt-4o")
    .preamble("Answer based on context.")
    .dynamic_context(2, index)  // retrieve top 2 docs per query
    .build();

let answer = rag_agent.prompt("What is X?").await?;
```

### Static Context (no vector store)
```rust
// rig-core/src/agent/builder.rs:148 and rig-core/src/extractor.rs:349
// AgentBuilder::context and ExtractorBuilder::context attach a static doc string.
let agent = client.agent("gpt-4o")
    .preamble("...")
    .context("doc 1 contents")
    .context("doc 2 contents")
    .build();
```

### Streaming responses (extra)
```rust
// rig-core/src/agent/prompt_request/streaming.rs
//   .multi_turn(turns: usize) — set multi-turn limit on a streaming PromptRequest
//   StreamingChat::response() -> &str   // accumulated text after stream ends
//   StreamingChat::usage() -> Usage     // token usage after stream ends
let mut stream = agent.stream_chat("Hello", vec![]).await?;
stream_to_stdout(&agent, &mut stream).await?;
println!("usage: {:?}", stream.usage());
```

### ToolSet (manual tool registry)
```rust
// rig-core/src/tool/mod.rs — ToolSet/ToolSetBuilder are PUBLIC, not internal
use rig::tool::{Tool, ToolSet, ToolSetBuilder};

let mut toolset = ToolSet::default();
toolset.add_tool(MyTool);              // mod.rs:309
toolset.add_tool_boxed(Box::new(other)); // mod.rs:315
let defs = toolset.get_tool_definitions().await?; // mod.rs:332

let toolset = ToolSetBuilder::default()
    .static_tool(MyTool)
    .build();
```

### Image / multimodal content
```rust
// rig-core/src/completion/message.rs
use rig::completion::message::{Image, ImageMediaType, ImageDetail};
// Image is a real struct used to attach images to messages for vision-enabled providers.
```

### Image generation (provider-specific)
```rust
// rig-core/src/image_generation.rs — public module
//   pub trait ImageGeneration<M>
//   pub trait ImageGenerationModel
//   pub struct ImageGenerationRequest, ImageGenerationRequestBuilder, ImageGenerationResponse
// Available on providers that support it (openai, xai, huggingface, bedrock):
let model = client.image_generation_model("dall-e-3");
let response = model.image_generation_request()
    .prompt("a cat")
    .build()
    .send()
    .await?;
```

### Transcription (provider-specific)
```rust
// rig-core/src/transcription.rs + per-provider transcription.rs files
//   pub trait Transcription<M>; pub trait TranscriptionModel
// Constants like groq::WHISPER_LARGE_V3 and huggingface::WHISPER_LARGE_V3 ARE real.
let model = client.transcription_model(rig::providers::groq::WHISPER_LARGE_V3);
let response = model.transcription_request()
    .load_audio_file("input.mp3")
    .build()
    .send()
    .await?;
```

### Provider model constants (selected — all real)
```rust
// rig-core/src/providers/openai/mod.rs, azure.rs, galadriel.rs, groq.rs, huggingface/mod.rs
//   openai::GPT_4O, GPT_4O_MINI, GPT_4_TURBO, GPT_3_5_TURBO
//   azure::GPT_4O, GPT_4O_MINI, GPT_4O_REALTIME_PREVIEW
//   galadriel::GPT_4O, GPT_4O_2024_05_13
//   groq::WHISPER_LARGE_V3, WHISPER_LARGE_V3_TURBO, LLAMA_3_3_70B_VERSATILE, etc.
//   huggingface::WHISPER_LARGE_V3, WHISPER_LARGE_V3_TURBO
//   anthropic::CLAUDE_3_5_SONNET, CLAUDE_3_HAIKU, etc.
```

### Provider client extras
```rust
// Most providers expose:
//   client.completion_model(model_name) -> CompletionModel
//   client.embedding_model(model_name) -> EmbeddingModel
//   client.transcription_model(model_name) -> TranscriptionModel  (where supported)
//   client.image_generation_model(model_name) -> ImageGenerationModel  (where supported)
//   client.extractor::<T>(model_name) -> ExtractorBuilder<T>
// OpenAI client also has: client.responses_api() — switches to Responses API
```

### RMCP tools (Anthropic-style remote tools)
```rust
// rig-core/src/tool/rmcp.rs and rig-core/src/tool/server.rs are public.
// ToolServer types and remote tool handling exist; APIs include get_tool_definitions(),
// add_tool(), add_tools() on ToolServer.
```

---

## DOES NOT EXIST — Common Hallucinations

These APIs are frequently hallucinated. NEVER use them:

### Axum
- `IntoResponseFailed` — not a real type
- `axum::extract::RequestParts` — not public API
- `#[axum::routing::get]` — not how routing works

### Leptos
- `create_derived_signal()` — doesn't exist, use Memo or closures
- `move_signal()` — doesn't exist
- `reactive_futures::ReadSignal` — wrong import path
- `leptos::server_fn_service` — not a public API
- `#[section]` — not a Leptos macro

### Rig
- `rig_ai::` — wrong namespace, use `rig::`
- `Agent::new(model)` — use `client.agent("model").build()`
- `.with_instructions()` — use `.preamble()`
- `EmbeddingModel::from_pretrained()` — use `client.embedding_model("name")`
- `#[tool]` macro — doesn't exist, implement Tool trait manually
- `ProviderRequest` — not a real type
- `send_to_provider()` — not a real function
- `preloaded_documents()` — not a real method
- `.with_retriever()` — use `.dynamic_context(n, index)`
