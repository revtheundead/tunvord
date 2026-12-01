/* Additions to TF-PSA-Crypto's default configuration for tunvord (appended to it).
 *
 * Threading: the server's connection threads and `tunvord pull` may use TLS and the crypto
 * library at once, and cpp-httplib requires Mbed TLS's mutexes for that. */
#define MBEDTLS_THREADING_C
#define MBEDTLS_THREADING_PTHREAD
