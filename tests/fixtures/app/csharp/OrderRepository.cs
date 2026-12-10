using System.ComponentModel.DataAnnotations.Schema;
using System.Data;
using Dapper;
using Microsoft.Data.SqlClient;
using Microsoft.EntityFrameworkCore;

namespace SpireSales.Data;

[Table("Orders", Schema = "dbo")]
public class Order
{
    public int OrderId { get; set; }
    public int CustomerId { get; set; }
    [Column("Status")]
    public string OrderStatus { get; set; } = "Open";          // property name differs from the column
    public decimal SubTotal { get; set; }
    public DateTime OrderDate { get; set; }
}

public class Customer                                           // mapped by the fluent API below
{
    public int CustomerId { get; set; }
    public string CustomerCode { get; set; } = "";
    public string Name { get; set; } = "";
    public string? Email { get; set; }
}

public class SalesContext : DbContext
{
    public DbSet<Order> Orders => Set<Order>();
    public DbSet<Customer> Customers => Set<Customer>();

    protected override void OnModelCreating(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<Customer>().ToTable("Customers", "dbo");
        modelBuilder.Entity<Customer>().Property(c => c.Name).HasColumnName("FullName");
    }
}

public class OrderRepository
{
    private readonly SalesContext _db;
    private readonly string _connectionString;

    public OrderRepository(SalesContext db, string connectionString)
    {
        _db = db;
        _connectionString = connectionString;
    }

    // EF Core LINQ: whole-entity read + literal predicate
    public Task<List<Order>> GetOpenOrdersAsync() =>
        _db.Orders.Where(o => o.OrderStatus == "Open").ToListAsync();

    // EF Core raw SQL, interpolated: SELECT * materialized into Customer
    public Task<List<Customer>> FindByCodeAsync(string code) =>
        _db.Customers.FromSqlInterpolated($"SELECT * FROM dbo.Customers WHERE CustomerCode = {code}").ToListAsync();

    // EF Core raw SQL write with a positional placeholder
    public Task<int> CloseOrderAsync(int orderId) =>
        _db.Database.ExecuteSqlRawAsync("UPDATE dbo.Orders SET Status = 'Closed' WHERE OrderId = {0}", orderId);

    // ADO.NET inline SQL, verbatim multi-line string
    public int CountShipped()
    {
        using var conn = new SqlConnection(_connectionString);
        using var cmd = new SqlCommand(@"
            SELECT COUNT(*)
            FROM dbo.Orders AS o
            WHERE o.Status = 'Shipped'", conn);
        conn.Open();
        return (int)cmd.ExecuteScalar();
    }

    // Dapper stored procedure with DynamicParameters (incl. OUTPUT)
    public async Task<int> ProcessBatchAsync(string status)
    {
        await using var conn = new SqlConnection(_connectionString);
        var p = new DynamicParameters();
        p.Add("@Status", status);
        p.Add("@LastStatus", dbType: DbType.String, size: 20, direction: ParameterDirection.Output);
        p.Add("@ProcessedCount", dbType: DbType.Int32, direction: ParameterDirection.Output);
        await conn.ExecuteAsync("dbo.usp_ProcessOrderBatch", p, commandType: CommandType.StoredProcedure);
        return p.Get<int>("@ProcessedCount");
    }

    // Dapper stored procedure with an anonymous parameter object
    public async Task<IEnumerable<dynamic>> SearchCustomersAsync(string pattern)
    {
        await using var conn = new SqlConnection(_connectionString);
        return await conn.QueryAsync("dbo.usp_SearchCustomers",
            new { NamePattern = pattern, SortColumn = "Email" },
            commandType: CommandType.StoredProcedure);
    }

    // ADO.NET stored procedure + SqlParameter + reader by column name
    public async Task<string?> GetCurrentStatusAsync(int customerId)
    {
        await using var conn = new SqlConnection(_connectionString);
        await using var cmd = new SqlCommand("dbo.usp_GetCustomerStatusReport", conn)
        {
            CommandType = CommandType.StoredProcedure
        };
        cmd.Parameters.Add(new SqlParameter("@CustomerId", SqlDbType.Int) { Value = customerId });
        await conn.OpenAsync();
        await using var reader = await cmd.ExecuteReaderAsync();
        return await reader.ReadAsync() ? (string)reader["CurrentStatus"] : null;
    }
}
