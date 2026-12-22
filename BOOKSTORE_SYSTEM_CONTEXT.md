# BookStore System Context (Grounded Reference)

This document is generated directly from the live `BookStore` Spring Boot source code (`C:\Users\Prem Sunil\BookStore`). It is used by the WhatsApp Vision POC (`qwen-whatsapp-poc`) to explain screenshots of errors, HTTP codes, UI banners, and stack traces in plain, layman's English.

---

## 1. Architecture Summary

- **Backend**: Java 25, Spring Boot, PostgreSQL (`jdbc:postgresql://localhost:5432/bookstoredb`, `spring.jpa.hibernate.ddl-auto=update`).
- **Security**: Stateless JWT (`Authorization: Bearer <token>`) via `JwtAuthenticationFilter` + `SecurityConfig`.
  - Unauthenticated requests to protected endpoints return **`401 Unauthorized`** (`HttpStatusEntryPoint(HttpStatus.UNAUTHORIZED)`).
  - Authenticated requests missing a required authority or role return **`403 Forbidden`**.
  - Seeded admin account: username `admin`, role `ADMIN`, granted all `Permission` enum values.
- **Exception Handling (`GlobalExceptionHandler`)**:
  - `MethodArgumentNotValidException` → **`400 Bad Request`** (`ProblemDetail`) with detail `"Request validation failed, Enter all the fields accurately"` and an `errors` map of `{field: message}`.
  - `ResponseStatusException` → `ProblemDetail` carrying the exact HTTP status (`400`, `403`, `404`, `409`, etc.) and `reason`.
  - Unhandled database/Jasper exceptions → **`500 Internal Server Error`** (e.g., PostgreSQL FK constraint violation or JasperReports `IllegalStateException`).
- **CORS**: Allows `http://localhost:5173` (React dev UI) with `Authorization` and `Content-Type` headers.

---

## 2. Endpoint & Authorization Matrix

| Method & Path | Required Authority / Role | Notes |
| --- | --- | --- |
| `POST /api/auth/register`, `POST /api/auth/login` | Public | Returns JWT (`jwt.expiration-ms=86400000` = 24h) |
| `GET /api/books/**`, `GET /api/authors/**` | Public | Catalog read endpoints |
| `POST /api/books/clearance/evaluate` | `BOOK_UPDATE` | Evaluates inactive books for clearance |
| `POST /api/books/**` | `BOOK_CREATE` | Creates book or increments quantity if identity matches |
| `PUT /api/books/**` | `BOOK_UPDATE` | Updates book |
| `DELETE /api/books/{id}` | `BOOK_DELETE` | Deletes book; returns `404` if missing, `204` on success |
| `POST /api/sell-requests/*/approve` | `SELL_APPROVE` | Approves user sell request |
| `POST /api/sell-requests/*/reject` | `SELL_APPROVE` | Rejects user sell request |
| `GET /api/sales/dashboard` | `SALES_DASHBOARD_READ` | Revenue, GST, clearance, used book, and active rental metrics |
| `GET /api/reports/**` | `REPORT_EXPORT` | JasperReports PDF GST invoice & sales summary |
| `/api/admin/**` | `ROLE_ADMIN` | Admin-only endpoints (including LangChain4j Admin Agent) |
| `GET /api/admin/diagnostics/books/{id}` | `ROLE_ADMIN` or `X-Diagnostic-Key` | Optional read-only diagnostic check for WhatsApp explainer |
| All other endpoints | Authenticated | Rentals, orders, cart, flags, sell-request submission |

---

## 3. Domain Rules & State Invariants

- **Book creation (`BookService.create`)**:
  - Required validated fields: `title`, `author`, `price` (> 0); optional positive `quantity`, `publishedYear`.
  - If `isbn` already exists for a **different** title, author, or edition → throws **`409 Conflict`**: `"ISBN already exists for a different book or edition: <isbn>"`.
  - If the exact same book (`title` + `author` + `edition` or matching `isbn`) already exists → increments `quantity` instead of creating a duplicate row.
- **Book deletion (`BookService.deleteById`)**:
  - Returns `404 Not Found` if `bookId` does not exist.
  - Because `rentals` (and `order_items` / `cart_items`) reference `books`, PostgreSQL blocks deleting a book with foreign-key references (`DataIntegrityViolationException` → `500 Internal Server Error`). Practically, a book with active rentals/borrows **cannot** be deleted until every borrower returns the book and any pending rent/late-fee settlement is cleared.
- **Rentals (`RentalService`)**:
  - Uses row-level `PESSIMISTIC_WRITE` lock (`bookRepository.findByIdForUpdate(bookId)`) to prevent overselling limited stock under concurrent requests.
  - Book not available for rent → **`400 Bad Request`**: `"Book is not available for rent"`.
  - Book stock `<= 0` → **`409 Conflict`**: `"Book is out of stock"`.
  - Non-admin returning another user's rental → **`403 Forbidden`**: `"You can only return your own rented books"`.
  - Returning an already-returned rental → **`409 Conflict`**: `"Book has already been returned"`.
  - Late fee calculation: `rental.late-fee-per-day` (default `50.00`) per day after `dueDate` (minimum 1 day).
- **Scheduled Clearance Job (`ClearanceScheduler`)**:
  - Runs via cron `0 0 2 * * *` in `Asia/Kolkata` (`bookstore.clearance.inactive-days=30`, `bookstore.clearance.discount-percent=20.00`).
  - Only flags books where `isClearance == false` and `pricingService.isEligibleForClearance(book)` is true.
- **JasperReports PDFs (`ReportService`)**:
  - Templates: `reports/gst_invoice.jrxml` and `reports/sales_gst_summary.jrxml`.
  - Any template compile/fill/export error throws `IllegalStateException("Failed to generate PDF report: <templatePath>")` → `500 Internal Server Error`.

---

## 4. Error-to-Layman Mapping

1. **Deleting a book currently rented/borrowed**
   - *What happened*: Someone still has this book borrowed (or linked rental/order records exist in PostgreSQL).
   - *Why blocked*: The database protects active rental history so records aren't orphaned.
   - *What to do*: Wait for the borrower to return the book and clear any pending rent/late fees before deleting it (or mark it unavailable for rent instead).

2. **Unauthorized (`401`) or Forbidden (`403`)**
   - *What happened*: Either your login session (JWT, valid 24 hours) expired/is missing (`401`), or a regular user (`ROLE_USER`) tried an admin-only action (`403`).
   - *What to do*: Log in again with an admin account (`ROLE_ADMIN`) that has the required permission (`BOOK_CREATE`, `BOOK_UPDATE`, `BOOK_DELETE`, `SELL_APPROVE`, `SALES_DASHBOARD_READ`, or `REPORT_EXPORT`).

3. **Duplicate ISBN (`409`) / Validation (`400`) / DB constraint (`500`)**
   - *What happened*: The ISBN already belongs to a different book/edition (`409`), a required field like title/author/price is missing or non-positive (`400`), or a PostgreSQL foreign-key/unique rule blocked the save/delete (`500`).
   - *What to do*: Check the highlighted fields in the form, verify the ISBN and edition are unique, and resolve any linked records first.

4. **JasperReports GST invoice / sales dashboard PDF failure (`500`)**
   - *What happened*: The server failed while compiling or filling `gst_invoice.jrxml` or `sales_gst_summary.jrxml`.
   - *What to do*: Verify the `.jrxml` template exists on the classpath, check that order/sales totals are non-null, and retry export. Check Spring Boot server logs for the exact Jasper line.

5. **Clearance-sale discount conflict or stock/quantity mismatch (`400` / `409`)**
   - *What happened*: The book is out of stock (`quantity <= 0`), not marked available for rent, or already flagged for clearance by the 2:00 AM IST scheduled job.
   - *What to do*: Restock quantity or wait for an active rental return, and check whether the clearance job already applied the 20% discount.

6. **Blurry, cropped, or partial screenshot**
   - *What happened*: The image is too blurry, dark, or cropped to read the error message, HTTP status, or ID reliably.
   - *What to do*: Please send a clearer, uncropped screenshot showing the full error banner, status code, and any book/rental ID.
