/**
 * Writes files into browser storage (OPFS) for browsers without
 * `FileSystemFileHandle.createWritable()` (Safari before 26), where the only way to write is a
 * sync access handle, which exists solely inside a Worker.
 */

const COPY_BLOCK_BYTES = 8 * 1024 * 1024;

export interface OpfsWriteRequest {
  readonly directories: readonly string[];
  readonly name: string;
  readonly data: Blob;
}

/** `null` on success, otherwise the error message. */
export type OpfsWriteResponse = string | null;

/** Older Safari returns promises from these, newer browsers do not; awaiting covers both. */
interface SyncAccessHandle {
  write(buffer: ArrayBuffer, options: { at: number }): number;
  truncate(size: number): void | Promise<void>;
  flush(): void | Promise<void>;
  close(): void | Promise<void>;
}

interface SyncCapableFileHandle extends FileSystemFileHandle {
  createSyncAccessHandle(): Promise<SyncAccessHandle>;
}

const workerScope = globalThis as unknown as {
  onmessage: ((event: MessageEvent<OpfsWriteRequest>) => void) | null;
  postMessage(message: OpfsWriteResponse): void;
};

async function writeFile({ directories, name, data }: OpfsWriteRequest): Promise<void> {
  let dir = await navigator.storage.getDirectory();
  for (const part of directories) {
    dir = await dir.getDirectoryHandle(part);
  }
  const fileHandle = (await dir.getFileHandle(name, { create: true })) as SyncCapableFileHandle;
  const access = await fileHandle.createSyncAccessHandle();
  try {
    await access.truncate(0);
    for (let at = 0; at < data.size; at += COPY_BLOCK_BYTES) {
      const block = await data.slice(at, at + COPY_BLOCK_BYTES).arrayBuffer();
      if (access.write(block, { at }) !== block.byteLength) {
        throw new Error('Browser storage is full.');
      }
    }
    await access.flush();
  } finally {
    await access.close();
  }
}

workerScope.onmessage = (event) => {
  writeFile(event.data).then(
    () => workerScope.postMessage(null),
    (error: unknown) =>
      workerScope.postMessage(error instanceof Error ? error.message : 'Storage write failed.'),
  );
};
