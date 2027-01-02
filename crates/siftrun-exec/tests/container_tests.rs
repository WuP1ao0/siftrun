#[cfg(windows)]
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::process::Command as StdCommand;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use siftrun_core::{
    CancelToken, CommandExecutor, ContainerRuntime, ErrorCode, ExecRequest, ExecTargetKind,
    ExecTargetSpec, ExecTermination, ExperimentId, LogStream, LogStreamSink, MAX_TIMEOUT_SECS,
};
use siftrun_exec::{
    ContainerExecutor, build_apptainer_env_vars, build_apptainer_exec_args, build_docker_run_args,
    docker_container_name, strip_windows_verbatim_prefix, validate_apptainer_bind_host_path,
};
use tokio::sync::Notify;

struct TempDirGuard {
    path: PathBuf,
    #[cfg(windows)]
    junctions: RefCell<Vec<PathBuf>>,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, Box<dyn Error>> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "siftrun_container_{prefix}_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            path: dir,
            #[cfg(windows)]
            junctions: RefCell::new(Vec::new()),
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }

    #[cfg(windows)]
    fn register_junction(&self, junction: PathBuf) {
        self.junctions.borrow_mut().push(junction);
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            for junction in self.junctions.borrow().iter().rev() {
                let _ = std::fs::remove_dir(junction);
            }
        }
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[derive(Default)]
struct RecordingSink {
    stdout: Mutex<Vec<u8>>,
    stderr: Mutex<Vec<u8>>,
    pids: Mutex<Vec<u32>>,
    stdout_notify: Notify,
}

impl RecordingSink {
    fn stdout_string(&self) -> String {
        let guard = match self.stdout.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        String::from_utf8_lossy(&guard).into_owned()
    }

    fn stderr_string(&self) -> String {
        let guard = match self.stderr.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        String::from_utf8_lossy(&guard).into_owned()
    }

    fn recorded_pids(&self) -> Vec<u32> {
        let guard = match self.pids.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    async fn wait_for_stdout_substring(&self, needle: &str, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let mut notified = pin!(self.stdout_notify.notified());
            notified.as_mut().enable();
            if self.stdout_string().contains(needle) {
                return true;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            if tokio::time::timeout(remaining, notified).await.is_err() {
                return self.stdout_string().contains(needle);
            }
        }
    }
}

impl LogStreamSink for RecordingSink {
    fn on_chunk(&self, stream: LogStream, bytes: &[u8]) {
        let target = match stream {
            LogStream::Stdout => &self.stdout,
            LogStream::Stderr => &self.stderr,
        };
        let mut guard = match target.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.extend_from_slice(bytes);
        drop(guard);
        if stream == LogStream::Stdout {
            self.stdout_notify.notify_waiters();
        }
    }

    fn on_pid(&self, pid: u32) {
        let mut guard = match self.pids.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(pid);
    }
}

fn build_test_runtime() -> Result<tokio::runtime::Runtime, Box<dyn Error>> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(rt)
}

fn find_python_binary() -> Result<String, Box<dyn Error>> {
    let candidates = if cfg!(windows) {
        ["python", "python3"]
    } else {
        ["python3", "python"]
    };
    for candidate in candidates {
        let ok = StdCommand::new(candidate)
            .arg("--version")
            .output()
            .map(|out| out.status.success())
            .unwrap_or(false);
        if ok {
            return Ok(candidate.to_owned());
        }
    }
    Err("python interpreter required for fake container script tests".into())
}

fn assert_no_forbidden_container_flags(args: &[String]) {
    let forbidden_exact = [
        "--privileged",
        "--pid=host",
        "--ipc=host",
        "--cap-add",
        "--device",
        "--security-opt",
        "--pid",
        "--ipc",
    ];
    for arg in args {
        for forbidden in forbidden_exact {
            assert_ne!(
                arg, forbidden,
                "forbidden container flag {forbidden} appeared in args: {args:?}"
            );
            assert!(
                !arg.starts_with(&format!("{forbidden}=")),
                "forbidden container flag prefix {forbidden}= appeared in args: {args:?}"
            );
        }
    }
}

fn canonical_host_string(path: &Path) -> Result<String, Box<dyn Error>> {
    let canon = std::fs::canonicalize(path)?;
    let stripped = strip_windows_verbatim_prefix(&canon);
    stripped
        .to_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| "non-UTF-8 test path".into())
}

#[test]
fn docker_argv_construction_enforces_isolation_and_forbids_unsafe_flags()
-> Result<(), Box<dyn Error>> {
    let temp = TempDirGuard::new("docker_args")?;
    let ws = temp.path().join("workspace");
    let data_train = ws.join("data").join("train");
    let checkpoints = ws.join("checkpoints");
    let run_cwd = ws.join("runs").join("exp1");
    std::fs::create_dir_all(&data_train)?;
    std::fs::create_dir_all(&checkpoints)?;
    std::fs::create_dir_all(&run_cwd)?;

    let mut env = BTreeMap::new();
    env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "0,1".to_owned());
    env.insert("LR".to_owned(), "0.001".to_owned());

    let request = ExecRequest {
        exp_id: ExperimentId::new("exp_docker_01")?,
        workspace_root: ws.clone(),
        cwd_rel: "runs/exp1".to_owned(),
        command: vec![
            "python3".to_owned(),
            "train.py".to_owned(),
            "--epochs".to_owned(),
            "5".to_owned(),
        ],
        env,
        target: ExecTargetSpec::Container {
            runtime: ContainerRuntime::Docker,
            image: "nvcr.io/nvidia/pytorch:24.07-py3".to_owned(),
            mounts: vec!["data/train".to_owned(), "checkpoints".to_owned()],
            allow_network: false,
            cpus: Some(4),
        },
        timeout_secs: 60,
    };

    let ws_str = canonical_host_string(&ws)?;
    let data_str = canonical_host_string(&data_train)?;
    let ckpt_str = canonical_host_string(&checkpoints)?;

    let args = build_docker_run_args(&request, Some((1000, 1000)))?;
    assert_no_forbidden_container_flags(&args);
    assert_eq!(
        args,
        vec![
            "run",
            "--rm",
            "--name",
            "siftrun-exp_docker_01",
            "--user",
            "1000:1000",
            "--mount",
            &format!("type=bind,src={ws_str},dst=/workspace"),
            "--mount",
            &format!("type=bind,src={data_str},dst=/workspace/data/train"),
            "--mount",
            &format!("type=bind,src={ckpt_str},dst=/workspace/checkpoints"),
            "-w",
            "/workspace/runs/exp1",
            "--network",
            "none",
            "--cpus",
            "4",
            "--gpus",
            "device=0,1",
            "-e",
            "CUDA_VISIBLE_DEVICES=0,1",
            "-e",
            "LR=0.001",
            "nvcr.io/nvidia/pytorch:24.07-py3",
            "python3",
            "train.py",
            "--epochs",
            "5",
        ]
    );

    let mut net_open = request.clone();
    net_open.cwd_rel = ".".to_owned();
    net_open.env.clear();
    net_open.env.insert(
        "cuda_visible_devices".to_owned(),
        "GPU-12345678-1234-1234-1234-123456789abc".to_owned(),
    );
    net_open.target = ExecTargetSpec::Container {
        runtime: ContainerRuntime::Docker,
        image: "ubuntu:22.04".to_owned(),
        mounts: Vec::new(),
        allow_network: true,
        cpus: None,
    };

    let open_args = build_docker_run_args(&net_open, None)?;
    assert_no_forbidden_container_flags(&open_args);
    assert!(!open_args.iter().any(|a| a == "--user"));
    assert!(!open_args.iter().any(|a| a == "--network"));
    assert!(!open_args.iter().any(|a| a == "--cpus"));
    assert!(
        open_args
            .windows(2)
            .any(|w| w[0] == "-w" && w[1] == "/workspace")
    );
    assert!(open_args.windows(2).any(|w| {
        w[0] == "--gpus" && w[1] == "device=GPU-12345678-1234-1234-1234-123456789abc"
    }));
    Ok(())
}

#[test]
fn apptainer_argv_construction_supports_docker_uri_and_workspace_sif() -> Result<(), Box<dyn Error>>
{
    let temp = TempDirGuard::new("apptainer_args")?;
    let ws = temp.path().join("workspace");
    let data = ws.join("data");
    let sub = ws.join("sub");
    let images = ws.join("images");
    std::fs::create_dir_all(&data)?;
    std::fs::create_dir_all(&sub)?;
    std::fs::create_dir_all(&images)?;
    let sif_file = images.join("env.sif");
    std::fs::write(&sif_file, b"SIF-STUB")?;
    let non_sif_file = images.join("env.img");
    std::fs::write(&non_sif_file, b"IMG-STUB")?;
    let dir_sif = images.join("folder.sif");
    std::fs::create_dir_all(&dir_sif)?;

    let mut env = BTreeMap::new();
    env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "0".to_owned());
    env.insert("FOO".to_owned(), "bar".to_owned());

    let request = ExecRequest {
        exp_id: ExperimentId::new("exp_app_01")?,
        workspace_root: ws.clone(),
        cwd_rel: "sub".to_owned(),
        command: vec!["python3".to_owned(), "train.py".to_owned()],
        env,
        target: ExecTargetSpec::Container {
            runtime: ContainerRuntime::Apptainer,
            image: "docker://ubuntu:22.04".to_owned(),
            mounts: vec!["data".to_owned()],
            allow_network: false,
            cpus: Some(2),
        },
        timeout_secs: 60,
    };

    let ws_str = canonical_host_string(&ws)?;
    let data_str = canonical_host_string(&data)?;
    let sif_str = canonical_host_string(&sif_file)?;

    let args = build_apptainer_exec_args(&request)?;
    assert_no_forbidden_container_flags(&args);
    assert!(!args.iter().any(|a| a == "--env" || a.starts_with("--env=")));
    assert_eq!(
        args,
        vec![
            "exec",
            "--containall",
            "--no-home",
            "--bind",
            &format!("{ws_str}:/workspace"),
            "--bind",
            &format!("{data_str}:/workspace/data"),
            "--pwd",
            "/workspace/sub",
            "--net",
            "--network",
            "none",
            "--nv",
            "docker://ubuntu:22.04",
            "python3",
            "train.py",
        ]
    );

    let mapped_env = build_apptainer_env_vars(&request.env)?;
    assert_eq!(
        mapped_env,
        vec![
            (
                "APPTAINERENV_CUDA_VISIBLE_DEVICES".to_owned(),
                "0".to_owned()
            ),
            ("APPTAINERENV_FOO".to_owned(), "bar".to_owned()),
        ]
    );

    let mut sif_req = request.clone();
    sif_req.env.clear();
    sif_req.cwd_rel = ".".to_owned();
    sif_req.target = ExecTargetSpec::Container {
        runtime: ContainerRuntime::Apptainer,
        image: "images/env.sif".to_owned(),
        mounts: Vec::new(),
        allow_network: true,
        cpus: None,
    };
    let sif_args = build_apptainer_exec_args(&sif_req)?;
    assert_no_forbidden_container_flags(&sif_args);
    assert!(!sif_args.iter().any(|a| a == "--net"));
    assert!(!sif_args.iter().any(|a| a == "--nv"));
    assert!(
        sif_args
            .windows(2)
            .any(|w| w[0] == "--pwd" && w[1] == "/workspace")
    );
    let image_pos = sif_args.len() - 3;
    assert_eq!(sif_args[image_pos], sif_str);

    for (bad_image, expected_code) in [
        ("images/env.img", ErrorCode::InvalidInput),
        ("images/folder.sif", ErrorCode::InvalidInput),
        ("images/.sif", ErrorCode::InvalidInput),
        ("library://ubuntu:22.04", ErrorCode::InvalidInput),
        ("file:///etc/passwd", ErrorCode::InvalidInput),
        ("/tmp/outside.sif", ErrorCode::PathTraversalDenied),
        ("../outside.sif", ErrorCode::PathTraversalDenied),
        ("C:/outside/env.sif", ErrorCode::PathTraversalDenied),
    ] {
        let mut bad_req = sif_req.clone();
        bad_req.target = ExecTargetSpec::Container {
            runtime: ContainerRuntime::Apptainer,
            image: bad_image.to_owned(),
            mounts: Vec::new(),
            allow_network: false,
            cpus: None,
        };
        let err = build_apptainer_exec_args(&bad_req)
            .err()
            .ok_or_else(|| format!("expected rejection for apptainer image {bad_image:?}"))?;
        assert_eq!(err.code(), expected_code, "image={bad_image:?}");
    }

    Ok(())
}

#[test]
fn container_rejects_cuda_visible_devices_env_and_comma_workspace_injections()
-> Result<(), Box<dyn Error>> {
    let temp = TempDirGuard::new("injections")?;
    let ws = temp.path().join("workspace");
    std::fs::create_dir_all(&ws)?;

    for bad_cuda in [
        "",
        "0,capabilities=utility",
        "0;id",
        "0, 1",
        ",0",
        "0,",
        "all",
        "GPU-",
        "\"0\"",
    ] {
        let mut env = BTreeMap::new();
        env.insert("CUDA_VISIBLE_DEVICES".to_owned(), bad_cuda.to_owned());
        let req = ExecRequest {
            exp_id: ExperimentId::new("exp_bad_cuda")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["python3".to_owned(), "-V".to_owned()],
            env,
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 30,
        };
        let err = build_docker_run_args(&req, None)
            .err()
            .ok_or_else(|| format!("expected docker rejection for CUDA={bad_cuda:?}"))?;
        assert_eq!(err.code(), ErrorCode::InvalidInput, "cuda={bad_cuda:?}");

        let mut app_req = req;
        app_req.target = ExecTargetSpec::Container {
            runtime: ContainerRuntime::Apptainer,
            image: "docker://ubuntu:22.04".to_owned(),
            mounts: Vec::new(),
            allow_network: false,
            cpus: None,
        };
        let app_err = build_apptainer_exec_args(&app_req)
            .err()
            .ok_or_else(|| format!("expected apptainer rejection for CUDA={bad_cuda:?}"))?;
        assert_eq!(app_err.code(), ErrorCode::InvalidInput, "cuda={bad_cuda:?}");
    }

    let mut dup_cuda_env = BTreeMap::new();
    dup_cuda_env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "0".to_owned());
    dup_cuda_env.insert("cuda_visible_devices".to_owned(), "1".to_owned());
    let dup_req = ExecRequest {
        exp_id: ExperimentId::new("exp_dup_cuda")?,
        workspace_root: ws.clone(),
        cwd_rel: ".".to_owned(),
        command: vec!["echo".to_owned(), "hi".to_owned()],
        env: dup_cuda_env,
        target: ExecTargetSpec::Container {
            runtime: ContainerRuntime::Docker,
            image: "ubuntu:22.04".to_owned(),
            mounts: Vec::new(),
            allow_network: false,
            cpus: None,
        },
        timeout_secs: 30,
    };
    assert_eq!(
        build_docker_run_args(&dup_req, None)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );

    for (k, v) in [
        ("1BAD", "val"),
        ("BAD-KEY", "val"),
        ("GOOD_KEY", "line1\nline2"),
        ("GOOD_KEY", "has\0nul"),
    ] {
        let mut env = BTreeMap::new();
        env.insert(k.to_owned(), v.to_owned());
        let req = ExecRequest {
            exp_id: ExperimentId::new("exp_bad_env")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["echo".to_owned(), "hi".to_owned()],
            env,
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 30,
        };
        assert_eq!(
            build_docker_run_args(&req, None).err().map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );
    }

    let comma_ws = temp.path().join("ws,rw");
    std::fs::create_dir_all(&comma_ws)?;
    let comma_req = ExecRequest {
        exp_id: ExperimentId::new("exp_comma_ws")?,
        workspace_root: comma_ws,
        cwd_rel: ".".to_owned(),
        command: vec!["echo".to_owned(), "hi".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Container {
            runtime: ContainerRuntime::Docker,
            image: "ubuntu:22.04".to_owned(),
            mounts: Vec::new(),
            allow_network: false,
            cpus: None,
        },
        timeout_secs: 30,
    };
    assert_eq!(
        build_docker_run_args(&comma_req, None)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );

    Ok(())
}

#[test]
fn container_mount_and_sif_reject_symlinks_and_windows_ntfs_junctions() -> Result<(), Box<dyn Error>>
{
    let temp = TempDirGuard::new("symlink_junction")?;
    let ws = temp.path().join("workspace");
    let nested = ws.join("nested");
    let real_inside = ws.join("real_inside");
    let outside = temp.path().join("outside");
    let outside_sub = outside.join("sub");
    std::fs::create_dir_all(&nested)?;
    std::fs::create_dir_all(&real_inside)?;
    std::fs::create_dir_all(&outside_sub)?;
    std::fs::write(outside.join("secret.txt"), b"top-secret")?;
    std::fs::write(outside.join("outside.sif"), b"SIF-OUTSIDE")?;

    #[cfg(unix)]
    {
        let link_dir = ws.join("link_dir");
        std::os::unix::fs::symlink(&outside, &link_dir)?;

        let nested_link = nested.join("link_outside");
        std::os::unix::fs::symlink(&outside, &nested_link)?;

        let internal_link = ws.join("internal_link");
        std::os::unix::fs::symlink(&real_inside, &internal_link)?;

        let images = ws.join("images");
        std::fs::create_dir_all(&images)?;
        let sif_link = images.join("escape.sif");
        std::os::unix::fs::symlink(outside.join("outside.sif"), &sif_link)?;

        for bad_mount in [
            "link_dir",
            "nested/link_outside",
            "nested/link_outside/sub",
            "internal_link",
        ] {
            let docker_req = ExecRequest {
                exp_id: ExperimentId::new("exp_unix_symlink_mount")?,
                workspace_root: ws.clone(),
                cwd_rel: ".".to_owned(),
                command: vec!["true".to_owned()],
                env: BTreeMap::new(),
                target: ExecTargetSpec::Container {
                    runtime: ContainerRuntime::Docker,
                    image: "ubuntu:22.04".to_owned(),
                    mounts: vec![bad_mount.to_owned()],
                    allow_network: false,
                    cpus: None,
                },
                timeout_secs: 30,
            };
            let err = build_docker_run_args(&docker_req, None)
                .err()
                .ok_or_else(|| format!("expected symlink mount denial for {bad_mount}"))?;
            assert_eq!(err.code(), ErrorCode::PathTraversalDenied);

            let app_mount_req = ExecRequest {
                exp_id: ExperimentId::new("exp_unix_symlink_app_mount")?,
                workspace_root: ws.clone(),
                cwd_rel: ".".to_owned(),
                command: vec!["true".to_owned()],
                env: BTreeMap::new(),
                target: ExecTargetSpec::Container {
                    runtime: ContainerRuntime::Apptainer,
                    image: "docker://ubuntu:22.04".to_owned(),
                    mounts: vec![bad_mount.to_owned()],
                    allow_network: false,
                    cpus: None,
                },
                timeout_secs: 30,
            };
            let app_err = build_apptainer_exec_args(&app_mount_req)
                .err()
                .ok_or_else(|| {
                    format!("expected apptainer symlink mount denial for {bad_mount}")
                })?;
            assert_eq!(app_err.code(), ErrorCode::PathTraversalDenied);
        }

        let cwd_symlink_req = ExecRequest {
            exp_id: ExperimentId::new("exp_unix_symlink_cwd")?,
            workspace_root: ws.clone(),
            cwd_rel: "link_dir".to_owned(),
            command: vec!["true".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 30,
        };
        assert_eq!(
            build_docker_run_args(&cwd_symlink_req, None)
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::PathTraversalDenied)
        );

        for bad_sif in ["images/escape.sif", "nested/link_outside/outside.sif"] {
            let app_req = ExecRequest {
                exp_id: ExperimentId::new("exp_unix_symlink_sif")?,
                workspace_root: ws.clone(),
                cwd_rel: ".".to_owned(),
                command: vec!["true".to_owned()],
                env: BTreeMap::new(),
                target: ExecTargetSpec::Container {
                    runtime: ContainerRuntime::Apptainer,
                    image: bad_sif.to_owned(),
                    mounts: Vec::new(),
                    allow_network: false,
                    cpus: None,
                },
                timeout_secs: 30,
            };
            let err = build_apptainer_exec_args(&app_req)
                .err()
                .ok_or_else(|| format!("expected symlink sif denial for {bad_sif}"))?;
            assert_eq!(err.code(), ErrorCode::PathTraversalDenied);
        }
    }

    #[cfg(windows)]
    {
        let junction_dir = ws.join("junction_dir");
        let nested_junction = nested.join("junc_outside");
        let internal_junction = ws.join("internal_junc");

        for (link, target) in [
            (&junction_dir, &outside),
            (&nested_junction, &outside),
            (&internal_junction, &real_inside),
        ] {
            let status = StdCommand::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(link)
                .arg(target)
                .output()?;
            assert!(
                status.status.success(),
                "mklink /J failed: {}",
                String::from_utf8_lossy(&status.stderr)
            );
            temp.register_junction(link.clone());
        }

        for bad_mount in [
            "junction_dir",
            "nested/junc_outside",
            "nested/junc_outside/sub",
            "internal_junc",
        ] {
            let docker_req = ExecRequest {
                exp_id: ExperimentId::new("exp_win_junc_mount")?,
                workspace_root: ws.clone(),
                cwd_rel: ".".to_owned(),
                command: vec!["true".to_owned()],
                env: BTreeMap::new(),
                target: ExecTargetSpec::Container {
                    runtime: ContainerRuntime::Docker,
                    image: "ubuntu:22.04".to_owned(),
                    mounts: vec![bad_mount.to_owned()],
                    allow_network: false,
                    cpus: None,
                },
                timeout_secs: 30,
            };
            let err = build_docker_run_args(&docker_req, None)
                .err()
                .ok_or_else(|| format!("expected junction mount denial for {bad_mount}"))?;
            assert_eq!(
                err.code(),
                ErrorCode::PathTraversalDenied,
                "mount={bad_mount}"
            );

            let app_mount_req = ExecRequest {
                exp_id: ExperimentId::new("exp_win_junc_app_mount")?,
                workspace_root: ws.clone(),
                cwd_rel: ".".to_owned(),
                command: vec!["true".to_owned()],
                env: BTreeMap::new(),
                target: ExecTargetSpec::Container {
                    runtime: ContainerRuntime::Apptainer,
                    image: "docker://ubuntu:22.04".to_owned(),
                    mounts: vec![bad_mount.to_owned()],
                    allow_network: false,
                    cpus: None,
                },
                timeout_secs: 30,
            };
            let app_err = build_apptainer_exec_args(&app_mount_req)
                .err()
                .ok_or_else(|| {
                    format!("expected apptainer junction mount denial for {bad_mount}")
                })?;
            assert_eq!(
                app_err.code(),
                ErrorCode::PathTraversalDenied,
                "mount={bad_mount}"
            );
        }

        let cwd_junc_req = ExecRequest {
            exp_id: ExperimentId::new("exp_win_junc_cwd")?,
            workspace_root: ws.clone(),
            cwd_rel: "junction_dir".to_owned(),
            command: vec!["true".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 30,
        };
        assert_eq!(
            build_docker_run_args(&cwd_junc_req, None)
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::PathTraversalDenied)
        );

        let sif_junc_req = ExecRequest {
            exp_id: ExperimentId::new("exp_win_junc_sif")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["true".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Apptainer,
                image: "nested/junc_outside/outside.sif".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 30,
        };
        assert_eq!(
            build_apptainer_exec_args(&sif_junc_req)
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::PathTraversalDenied)
        );
    }

    Ok(())
}

#[test]
fn container_missing_binary_returns_runtime_unavailable_execution_failure()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("missing_bin")?;
    let ws = temp.path().join("workspace");
    std::fs::create_dir_all(&ws)?;

    let executor = ContainerExecutor::new()
        .with_docker_bin("__siftrun_nonexistent_docker_binary_999__")
        .with_apptainer_bin("__siftrun_nonexistent_apptainer_binary_999__");
    assert_eq!(executor.target_kind(), ExecTargetKind::Container);

    rt.block_on(async {
        let docker_req = ExecRequest {
            exp_id: ExperimentId::new("exp_missing_docker")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["python3".to_owned(), "-V".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 15,
        };
        let sink = Arc::new(RecordingSink::default());
        let docker_err = executor
            .execute(&docker_req, CancelToken::new(), sink.clone())
            .await
            .err()
            .ok_or("expected missing docker binary failure")?;
        assert_eq!(docker_err.code(), ErrorCode::ExecutionFailure);
        assert!(
            docker_err
                .to_string()
                .contains("container_runtime_unavailable")
        );
        assert!(docker_err.to_string().contains("docker"));

        let app_req = ExecRequest {
            exp_id: ExperimentId::new("exp_missing_apptainer")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["python3".to_owned(), "-V".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Apptainer,
                image: "docker://ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 15,
        };
        let app_err = executor
            .execute(&app_req, CancelToken::new(), sink.clone())
            .await
            .err()
            .ok_or("expected missing apptainer binary failure")?;
        assert_eq!(app_err.code(), ErrorCode::ExecutionFailure);
        assert!(
            app_err
                .to_string()
                .contains("container_runtime_unavailable")
        );
        assert!(app_err.to_string().contains("apptainer"));

        let wrong_target = ExecRequest {
            exp_id: ExperimentId::new("exp_wrong_target")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["echo".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 15,
        };
        let wrong_err = executor
            .execute(&wrong_target, CancelToken::new(), sink)
            .await
            .err()
            .ok_or("expected invalid target error")?;
        assert_eq!(wrong_err.code(), ErrorCode::InvalidInput);
        Ok::<(), Box<dyn Error>>(())
    })
}

fn write_fake_container_script(dir: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let script_path = dir.join("fake_runtime.py");
    let script = r#"
import json, os, pathlib, sys, time

def out_b(data):
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()

def err_b(data):
    sys.stderr.buffer.write(data)
    sys.stderr.buffer.flush()

args = sys.argv[1:]
mode_file = os.environ.get("SIFTRUN_FAKE_ARGS_FILE")
kill_file = os.environ.get("SIFTRUN_FAKE_KILL_FILE")

if len(args) >= 2 and args[0] == "kill":
    if kill_file:
        pathlib.Path(kill_file).write_text(args[1], encoding="utf-8")
    out_b(("killed:" + args[1] + "\n" + ("K" * 8192) + "\n").encode("utf-8"))
    err_b(("kill-stderr:" + ("E" * 8192) + "\n").encode("utf-8"))
    sys.exit(0)

if mode_file:
    pathlib.Path(mode_file).write_text(json.dumps(args), encoding="utf-8")

if "MODE_SLEEP" in args:
    out_b(b"container-ready\n")
    err_b(b"container-running-stderr\n")
    time.sleep(30)
    sys.exit(0)

if "MODE_EXIT_7" in args:
    out_b(b"before-fail\n")
    err_b(b"simulated-container-error\n")
    sys.exit(7)

out_b(b"container-stdout-line1\ncontainer-stdout-line2\n")
err_b(b"container-stderr-line1\n")
sys.exit(0)
"#;
    std::fs::write(&script_path, script.trim_start())?;
    Ok(script_path)
}

#[test]
fn container_live_fake_docker_streams_cancels_and_times_out_with_docker_kill()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let python = find_python_binary()?;
    let temp = TempDirGuard::new("fake_docker_live")?;
    let ws = temp.path().join("workspace");
    std::fs::create_dir_all(&ws)?;
    let script = write_fake_container_script(temp.path())?;
    let args_dump = temp.path().join("docker_args.json");
    let kill_dump = temp.path().join("docker_kill.txt");

    let script_wrapper = temp.path().join(if cfg!(windows) {
        "fake_docker.cmd"
    } else {
        "fake_docker.sh"
    });
    #[cfg(windows)]
    {
        let content = format!(
            "@echo off\r\nset \"SIFTRUN_FAKE_ARGS_FILE={}\"\r\nset \"SIFTRUN_FAKE_KILL_FILE={}\"\r\n\"{}\" \"{}\" %*\r\n",
            args_dump.display(),
            kill_dump.display(),
            python,
            script.display()
        );
        std::fs::write(&script_wrapper, content)?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let content = format!(
            "#!/bin/sh\nexport SIFTRUN_FAKE_ARGS_FILE='{}'\nexport SIFTRUN_FAKE_KILL_FILE='{}'\nexec '{}' '{}' \"$@\"\n",
            args_dump.display(),
            kill_dump.display(),
            python,
            script.display()
        );
        std::fs::write(&script_wrapper, content)?;
        let mut perms = std::fs::metadata(&script_wrapper)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_wrapper, perms)?;
    }

    let executor = ContainerExecutor::new()
        .with_docker_bin(&script_wrapper)
        .with_kill_timeout(Duration::from_secs(5));

    rt.block_on(async {
        let ok_req = ExecRequest {
            exp_id: ExperimentId::new("exp_live_ok")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["python3".to_owned(), "train.py".to_owned()],
            env: BTreeMap::from([("SEED".to_owned(), "42".to_owned())]),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: Some(2),
            },
            timeout_secs: 15,
        };
        let sink = Arc::new(RecordingSink::default());
        let outcome = executor
            .execute(&ok_req, CancelToken::new(), sink.clone())
            .await?;
        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(0));
        assert!(outcome.os_pid.is_some());
        assert!(!sink.recorded_pids().is_empty());
        assert_eq!(
            sink.stdout_string(),
            "container-stdout-line1\ncontainer-stdout-line2\n"
        );
        assert_eq!(sink.stderr_string(), "container-stderr-line1\n");

        let dumped_json = std::fs::read_to_string(&args_dump)?;
        let dumped_args: Vec<String> = serde_json::from_str(&dumped_json)?;
        assert_no_forbidden_container_flags(&dumped_args);
        assert!(
            dumped_args
                .windows(2)
                .any(|w| w[0] == "--name" && w[1] == "siftrun-exp_live_ok")
        );
        assert!(
            dumped_args
                .windows(2)
                .any(|w| w[0] == "--network" && w[1] == "none")
        );
        #[cfg(unix)]
        assert!(dumped_args.iter().any(|a| a == "--user"));
        #[cfg(windows)]
        assert!(!dumped_args.iter().any(|a| a == "--user"));

        let fail_req = ExecRequest {
            exp_id: ExperimentId::new("exp_live_fail")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["MODE_EXIT_7".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 15,
        };
        let fail_sink = Arc::new(RecordingSink::default());
        let fail_out = executor
            .execute(&fail_req, CancelToken::new(), fail_sink.clone())
            .await?;
        assert_eq!(fail_out.termination, ExecTermination::Completed);
        assert_eq!(fail_out.exit_code, Some(7));
        assert_eq!(fail_sink.stderr_string(), "simulated-container-error\n");

        let cancel_exp = ExperimentId::new("exp_live_cancel")?;
        let cancel_req = ExecRequest {
            exp_id: cancel_exp.clone(),
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["MODE_SLEEP".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 30,
        };
        let cancel_token = CancelToken::new();
        let cancel_trigger = cancel_token.clone();
        let cancel_sink = Arc::new(RecordingSink::default());
        let wait_sink = Arc::clone(&cancel_sink);
        let cancel_task = tokio::spawn(async move {
            let ready = wait_sink
                .wait_for_stdout_substring("container-ready", Duration::from_secs(10))
                .await;
            assert!(ready, "expected fake container to emit ready line");
            cancel_trigger.cancel();
        });

        let start = Instant::now();
        let cancel_out = executor
            .execute(&cancel_req, cancel_token, cancel_sink.clone())
            .await?;
        cancel_task.await?;
        assert_eq!(cancel_out.termination, ExecTermination::Cancelled);
        assert_eq!(cancel_out.exit_code, None);
        assert!(start.elapsed() < Duration::from_secs(10));
        assert_eq!(
            std::fs::read_to_string(&kill_dump)?,
            docker_container_name(&cancel_exp)
        );

        let _ = std::fs::remove_file(&kill_dump);
        let timeout_exp = ExperimentId::new("exp_live_timeout")?;
        let timeout_req = ExecRequest {
            exp_id: timeout_exp.clone(),
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["MODE_SLEEP".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 1,
        };
        let timeout_sink = Arc::new(RecordingSink::default());
        let timeout_start = Instant::now();
        let timeout_out = executor
            .execute(&timeout_req, CancelToken::new(), timeout_sink)
            .await?;
        assert_eq!(timeout_out.termination, ExecTermination::TimedOut);
        assert_eq!(timeout_out.exit_code, None);
        assert!(timeout_start.elapsed() < Duration::from_secs(10));
        assert_eq!(
            std::fs::read_to_string(&kill_dump)?,
            docker_container_name(&timeout_exp)
        );

        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn container_live_fake_apptainer_streams_and_cancels() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let python = find_python_binary()?;
    let temp = TempDirGuard::new("fake_apptainer_live")?;
    let ws = temp.path().join("workspace");
    std::fs::create_dir_all(&ws)?;
    let script = write_fake_container_script(temp.path())?;

    let executor = ContainerExecutor::new().with_apptainer_command(&python, [script.as_os_str()]);

    rt.block_on(async {
        let req = ExecRequest {
            exp_id: ExperimentId::new("exp_app_live_ok")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["python3".to_owned(), "eval.py".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Apptainer,
                image: "docker://ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 15,
        };
        let sink = Arc::new(RecordingSink::default());
        let out = executor
            .execute(&req, CancelToken::new(), sink.clone())
            .await?;
        assert_eq!(out.termination, ExecTermination::Completed);
        assert_eq!(out.exit_code, Some(0));
        assert_eq!(
            sink.stdout_string(),
            "container-stdout-line1\ncontainer-stdout-line2\n"
        );
        assert_eq!(sink.stderr_string(), "container-stderr-line1\n");

        let cancel_req = ExecRequest {
            exp_id: ExperimentId::new("exp_app_live_cancel")?,
            workspace_root: ws.clone(),
            cwd_rel: ".".to_owned(),
            command: vec!["MODE_SLEEP".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Apptainer,
                image: "docker://ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 30,
        };
        let cancel = CancelToken::new();
        let trigger = cancel.clone();
        let cancel_sink = Arc::new(RecordingSink::default());
        let wait_sink = Arc::clone(&cancel_sink);
        let task = tokio::spawn(async move {
            let ready = wait_sink
                .wait_for_stdout_substring("container-ready", Duration::from_secs(10))
                .await;
            assert!(ready, "expected fake apptainer to emit ready line");
            trigger.cancel();
        });

        let start = Instant::now();
        let cancel_out = executor.execute(&cancel_req, cancel, cancel_sink).await?;
        task.await?;
        assert_eq!(cancel_out.termination, ExecTermination::Cancelled);
        assert_eq!(cancel_out.exit_code, None);
        assert!(start.elapsed() < Duration::from_secs(10));

        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn apptainer_passes_comma_containing_env_via_apptainerenv_without_env_flag()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let python = find_python_binary()?;
    let temp = TempDirGuard::new("apptainer_env_commas")?;
    let ws = temp.path().join("workspace");
    std::fs::create_dir_all(&ws)?;

    let dump_path = temp.path().join("apptainer_capture.json");
    let fake_script = temp.path().join("fake_apptainer_env.py");
    let script_body = r#"
import json, os, pathlib, sys
dump_file = sys.argv[1]
cli_args = sys.argv[2:]
env_subset = {
    k: v for k, v in os.environ.items()
    if k.upper().startswith("APPTAINERENV_") or k.upper().startswith("SINGULARITYENV_")
}
pathlib.Path(dump_file).write_text(
    json.dumps({"args": cli_args, "env": env_subset}),
    encoding="utf-8",
)
sys.stdout.buffer.write(b"apptainer-env-ok\n")
sys.stdout.buffer.flush()
"#;
    std::fs::write(&fake_script, script_body.trim_start())?;

    let mut env = BTreeMap::new();
    env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "0,1".to_owned());
    env.insert(
        "FOO".to_owned(),
        "bar,LD_PRELOAD=/workspace/evil.so".to_owned(),
    );

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_app_comma_env")?,
        workspace_root: ws,
        cwd_rel: ".".to_owned(),
        command: vec!["python3".to_owned(), "train.py".to_owned()],
        env: env.clone(),
        target: ExecTargetSpec::Container {
            runtime: ContainerRuntime::Apptainer,
            image: "docker://ubuntu:22.04".to_owned(),
            mounts: Vec::new(),
            allow_network: false,
            cpus: None,
        },
        timeout_secs: 15,
    };

    let cli_args = build_apptainer_exec_args(&req)?;
    assert!(
        !cli_args
            .iter()
            .any(|a| a == "--env" || a.starts_with("--env="))
    );
    assert!(cli_args.iter().any(|a| a == "--nv"));
    assert_eq!(
        build_apptainer_env_vars(&env)?,
        vec![
            (
                "APPTAINERENV_CUDA_VISIBLE_DEVICES".to_owned(),
                "0,1".to_owned()
            ),
            (
                "APPTAINERENV_FOO".to_owned(),
                "bar,LD_PRELOAD=/workspace/evil.so".to_owned()
            ),
        ]
    );

    let executor = ContainerExecutor::new()
        .with_apptainer_command(&python, [fake_script.as_os_str(), dump_path.as_os_str()]);

    rt.block_on(async {
        let sink = Arc::new(RecordingSink::default());
        let outcome = executor
            .execute(&req, CancelToken::new(), sink.clone())
            .await?;
        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(0));
        assert_eq!(sink.stdout_string(), "apptainer-env-ok\n");

        let captured_raw = std::fs::read_to_string(&dump_path)?;
        let captured: serde_json::Value = serde_json::from_str(&captured_raw)?;
        let observed_args: Vec<String> = serde_json::from_value(
            captured
                .get("args")
                .cloned()
                .ok_or("missing args in apptainer capture")?,
        )?;
        assert!(
            !observed_args
                .iter()
                .any(|a| a == "--env" || a.starts_with("--env="))
        );
        assert!(observed_args.iter().any(|a| a == "--nv"));

        let observed_env = captured
            .get("env")
            .and_then(serde_json::Value::as_object)
            .ok_or("missing env map in apptainer capture")?;
        assert_eq!(
            observed_env
                .get("APPTAINERENV_CUDA_VISIBLE_DEVICES")
                .and_then(serde_json::Value::as_str),
            Some("0,1")
        );
        assert_eq!(
            observed_env
                .get("APPTAINERENV_FOO")
                .and_then(serde_json::Value::as_str),
            Some("bar,LD_PRELOAD=/workspace/evil.so")
        );
        assert!(!observed_env.contains_key("APPTAINERENV_LD_PRELOAD"));
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn apptainer_rejects_colon_containing_bind_host_paths() -> Result<(), Box<dyn Error>> {
    assert!(validate_apptainer_bind_host_path("/tmp/workspace").is_ok());

    #[cfg(windows)]
    {
        assert!(validate_apptainer_bind_host_path(r"C:\workspace\run").is_ok());
        assert!(validate_apptainer_bind_host_path("C:/workspace/run").is_ok());
    }
    #[cfg(not(windows))]
    {
        assert_eq!(
            validate_apptainer_bind_host_path(r"C:\workspace\run")
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );
    }

    for bad_path in [
        "/tmp/ws:ro",
        "/tmp/a:b/ws",
        r"C:\workspace:ro",
        r"C:\workspace\sub:ro",
        "C:relative_path",
        "C:",
        r"\\server\share\a:b",
    ] {
        let err = validate_apptainer_bind_host_path(bad_path)
            .err()
            .ok_or_else(|| format!("expected colon host path rejection for {bad_path:?}"))?;
        assert_eq!(err.code(), ErrorCode::InvalidInput, "path={bad_path:?}");
    }

    #[cfg(unix)]
    {
        let temp = TempDirGuard::new("apptainer_colon_dir")?;
        let colon_ws = temp.path().join("ws:ro");
        std::fs::create_dir_all(&colon_ws)?;
        let req = ExecRequest {
            exp_id: ExperimentId::new("exp_app_colon_ws")?,
            workspace_root: colon_ws,
            cwd_rel: ".".to_owned(),
            command: vec!["true".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Apptainer,
                image: "docker://ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 15,
        };
        assert_eq!(
            build_apptainer_exec_args(&req).err().map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );
    }

    Ok(())
}

#[test]
fn container_duration_max_kill_timeout_clamps_without_panicking() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let python = find_python_binary()?;
    let temp = TempDirGuard::new("docker_dur_max")?;
    let ws = temp.path().join("workspace");
    std::fs::create_dir_all(&ws)?;
    let script = write_fake_container_script(temp.path())?;

    let executor = ContainerExecutor::new()
        .with_docker_command(&python, [script.as_os_str()])
        .with_kill_timeout(Duration::MAX);
    assert!(executor.kill_timeout() <= Duration::from_secs(MAX_TIMEOUT_SECS));

    rt.block_on(async {
        let req = ExecRequest {
            exp_id: ExperimentId::new("exp_docker_dur_max")?,
            workspace_root: ws,
            cwd_rel: ".".to_owned(),
            command: vec!["MODE_SLEEP".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            },
            timeout_secs: 30,
        };
        let cancel = CancelToken::new();
        let trigger = cancel.clone();
        let sink = Arc::new(RecordingSink::default());
        let wait_sink = Arc::clone(&sink);
        let task = tokio::spawn(async move {
            let ready = wait_sink
                .wait_for_stdout_substring("container-ready", Duration::from_secs(10))
                .await;
            assert!(ready, "expected fake docker ready line");
            trigger.cancel();
        });

        let out = executor.execute(&req, cancel, sink).await?;
        task.await?;
        assert_eq!(out.termination, ExecTermination::Cancelled);
        assert_eq!(out.exit_code, None);
        Ok::<(), Box<dyn Error>>(())
    })
}
