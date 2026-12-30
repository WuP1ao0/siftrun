use std::future::{Future, poll_fn};
use std::pin::pin;
use std::sync::Arc;
use std::task::Poll;

use rmcp::service::{QuitReason, ServerInitializeError, serve_server};
use siftrun_worker::WorkerRuntime;

use crate::McpAppError;
use crate::server::SiftrunMcpServer;

enum StartupRace<T> {
    Served(T),
    Signal,
}

pub async fn serve_stdio(runtime: Arc<WorkerRuntime>) -> Result<(), McpAppError> {
    let handler = SiftrunMcpServer::new(Arc::clone(&runtime))?;
    let transport = rmcp::transport::io::stdio();

    let startup = {
        let mut serve_fut = pin!(serve_server(handler, transport));
        let mut signal_fut = pin!(wait_for_shutdown_signal());
        poll_fn(|cx| {
            if let Poll::Ready(result) = serve_fut.as_mut().poll(cx) {
                return Poll::Ready(StartupRace::Served(result));
            }
            if signal_fut.as_mut().poll(cx).is_ready() {
                return Poll::Ready(StartupRace::Signal);
            }
            Poll::Pending
        })
        .await
    };

    let running = match startup {
        StartupRace::Signal => {
            runtime.shutdown().await;
            return Ok(());
        }
        StartupRace::Served(Ok(running)) => running,
        StartupRace::Served(Err(ServerInitializeError::ConnectionClosed(_)))
        | StartupRace::Served(Err(ServerInitializeError::Cancelled)) => {
            runtime.shutdown().await;
            return Ok(());
        }
        StartupRace::Served(Err(err)) => {
            runtime.shutdown().await;
            return Err(McpAppError::Transport(err.to_string()));
        }
    };

    let cancel_handle = running.cancellation_token();
    let signal_task = tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        cancel_handle.cancel();
    });

    let wait_outcome = running.waiting().await;
    signal_task.abort();
    let _ = signal_task.await;

    runtime.shutdown().await;

    match wait_outcome {
        Ok(QuitReason::Closed) | Ok(QuitReason::Cancelled) => Ok(()),
        Ok(QuitReason::JoinError(err)) => Err(McpAppError::Transport(err.to_string())),
        Ok(_) => Ok(()),
        Err(err) => Err(McpAppError::Transport(err.to_string())),
    }
}

#[cfg(unix)]
async fn wait_for_shutdown_signal() {
    let mut ctrl_c = pin!(tokio::signal::ctrl_c());
    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
    poll_fn(|cx| {
        if ctrl_c.as_mut().poll(cx).is_ready() {
            return Poll::Ready(());
        }
        if let Some(stream) = sigterm.as_mut()
            && stream.poll_recv(cx).is_ready()
        {
            return Poll::Ready(());
        }
        Poll::Pending
    })
    .await;
}

#[cfg(not(unix))]
async fn wait_for_shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
